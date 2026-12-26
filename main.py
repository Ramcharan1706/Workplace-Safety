"""Workplace Safety AI v2: monitoring, evidence-aware analytics, and saved history."""
from __future__ import annotations
from contextlib import ExitStack
import hmac
import io
import math
import struct
import wave
import json
import os
from pathlib import Path
import tempfile
import time
from uuid import uuid4

import pandas as pd
import streamlit as st

from analytics.comparison import compare_periods
from core.detector import YoloDetector
from core.overlay import annotate_frame
from core.pipeline import SafetyPipeline
from core.session import MonitorRun
from core.schemas import RiskLevel
from storage.database import Database, StorageError
from storage.export import summary_csv

ROOT = Path(__file__).resolve().parent

def setting(key, default=None):
    if key in os.environ:
        return os.environ[key]
    try:
        return st.secrets.get(key,default)
    except Exception:
        return default

def beep():
    out=io.BytesIO()
    with wave.open(out,"wb") as audio:
        audio.setparams((1,2,16000,0,"NONE","not compressed"))
        audio.writeframes(b"".join(struct.pack("<h",int(5000*math.sin(2*math.pi*650*i/16000)*min(1,i/200,(3000-i)/200))) for i in range(3000)))
    return out.getvalue()

def sound_alert(run,slot,enabled):
    if not enabled: return
    with run.lock:
        count=sum(e.severity==RiskLevel.DANGER for e in run.events)
    previous=st.session_state.get("beep-"+run.session_id,0)
    if count>previous:
        st.session_state["beep-"+run.session_id]=count
        slot.audio(beep(),format="audio/wav",autoplay=True)

def pct(value):
    return "N/A" if value is None else f"{value:.1%}"

def points(value):
    return "N/A" if value is None else f"{value*100:+.1f} pp"

@st.cache_resource(show_spinner=False, max_entries=4)
def load_detector(model_path, confidence, iou):
    model = YoloDetector(model_path,confidence,iou)
    model.load()
    return model

def create_run(model_path,confidence,iou,proximity,ppe_conf,mode,seconds):
    if not Path(model_path).is_file():
        raise ValueError("Model weights are missing. Configure WPS_YOLO_MODEL with a trusted local .pt file.")
    detector = load_detector(model_path,confidence,iou)
    return MonitorRun(SafetyPipeline(detector,proximity,ppe_conf),mode,model_path,seconds)

def capabilities(detector):
    names=set(detector.available_classes())
    st.caption("Verified model label capabilities")
    cols=st.columns(4)
    for col,name in zip(cols,("person","helmet","vest","machinery")):
        col.metric(name.title(),"Available" if name in names else "Not available")
    if not {"person","helmet","vest","machinery"}.issubset(names):
        st.warning("Model coverage is incomplete. Unsupported checks remain Unknown; use a validated PPE model.")

def render_metrics(summary):
    cols=st.columns(4)
    cols[0].metric("Worker tracks",summary.get("total_workers_detected",0))
    cols[1].metric("New incidents",summary.get("total_violations",0))
    cols[2].metric("Observed compliance",pct(summary.get("compliance_rate")))
    cols[3].metric("Full check coverage",pct(summary.get("assessment_coverage")))
    if summary.get("session_verdict"):
        st.markdown(f"**{summary['session_verdict']}** — {summary.get('session_reason','')}")
    if summary.get("interruption"): st.warning(summary["interruption"])
    st.caption(f"{summary.get('frames_processed',0)} frames · {summary.get('person_observations',0)} person observations · "
               f"{summary.get('total_unknown_assessments',0)} unknown assessments")

def report(summary,rows=None, key="latest"):
    render_metrics(summary)
    a,b,c,d=st.columns(4)
    a.metric("Helmet detected",pct(summary.get("helmet_compliance_rate")))
    b.metric("Helmet coverage",pct(summary.get("helmet_check_coverage")))
    c.metric("Vest detected",pct(summary.get("vest_compliance_rate")))
    d.metric("Vest coverage",pct(summary.get("vest_check_coverage")))
    left,right=st.columns(2)
    with left:
        st.subheader("Incident breakdown")
        distribution=summary.get("violation_distribution",{})
        if distribution:
            st.bar_chart(pd.DataFrame({"Rule":list(distribution),"Incidents":list(distribution.values())}),
                         x="Rule",y="Incidents")
        else:
            st.info("No observed incidents in this session.")
    with right:
        st.subheader("Observed compliance trend")
        series=summary.get("compliance_trend",[])
        if series:
            st.line_chart(pd.DataFrame({"Observation":range(1,len(series)+1),
                                       "Compliance (%)":[v for _,v in series]}).set_index("Observation"))
        else:
            st.info("No verifiable compliance trend.")
    scores=summary.get("score_trend",[])
    if scores:
        st.subheader("Observed safety score trend")
        st.line_chart(pd.DataFrame({"Observation":range(1,len(scores)+1),"Score":[v for _,v in scores]}).set_index("Observation"))
    if rows:
        st.subheader("Recent person assessments")
        df=pd.DataFrame(rows)
        statuses=st.multiselect("Filter status",sorted(df.status.unique()),key=f"filter-{key}")
        st.dataframe(df[df.status.isin(statuses)] if statuses else df,hide_index=True,use_container_width=True)
        st.download_button("Export recent assessments",df.to_csv(index=False).encode(),"assessments.csv","text/csv",key=f"rows-{key}")
    st.download_button("Export session summary",summary_csv(summary),"summary.csv","text/csv",key=f"export-{key}")

def database_setup():
    url=setting("DATABASE_URL")
    code=setting("WPS_ACCESS_CODE")
    if url and (not code or code=="replace-with-a-long-random-passphrase"):
        st.error("Set a private WPS_ACCESS_CODE before connecting a shared database.")
        st.stop()
    if code:
        if not st.session_state.get("authenticated"):
            candidate=st.text_input("Workspace access code",type="password")
            if st.button("Unlock workspace"):
                if hmac.compare_digest(str(candidate).encode(),str(code).encode()):
                    st.session_state.authenticated=True
                    st.rerun()
                st.error("Incorrect access code.")
            st.stop()
        workspace=str(setting("WPS_WORKSPACE_ID","workplace-safety"))
    else:
        workspace=st.session_state.setdefault("private_workspace",str(uuid4()))
    db=Database(url,ROOT/"results"/"workplace.sqlite3")
    return db,workspace

def initialize_db(db):
    db.initialize()
    st.session_state.db_ready=True

def save_run(run,db,workspace):
    session=run.finish()
    st.session_state.latest=session
    st.session_state.recent_rows=run.recent_rows()
    # Preserve a failed save in session state for user-triggered retry.
    st.session_state.pending=(session,list(run.events))
    try:
        initialize_db(db)
        db.save_session(workspace,session,run.events)
    except StorageError as exc:
        st.warning(f"{exc} Session is retained in this browser tab until you retry.")
        return False
    st.session_state.pop("pending",None)
    st.session_state.pop("history",None)
    st.session_state.pop("history_events",None)
    st.success(f"Session saved to {db.backend}.")
    return True

def render_video_result(run,result,frame,slot,metrics,alert):
    if result is None: return
    slot.image(annotate_frame(frame,result),channels="BGR",caption=f"{result.camera_id} · Inference {result.fps:.1f} FPS",
               use_container_width=True)
    summary=run.snapshot()
    metrics.info(f"{summary['total_workers_detected']} tracks · {summary['total_violations']} incidents · "
                 f"Observed compliance {pct(summary['compliance_rate'])}")
    if any(a.risk_level==RiskLevel.DANGER for a in result.assessments):
        alert.error("Potential high-risk condition detected. Human review required.")
    elif any(a.risk_level==RiskLevel.WARNING for a in result.assessments):
        alert.warning("Potential PPE violation detected.")
    elif not result.assessments or any(a.status=="Unknown" for a in result.assessments):
        alert.warning("Check unavailable or no worker detected.")
    else:
        alert.info("Observed checks passed. Not a safety certification.")

def video_session(run,uploads,camera_index,sound=False):
    import cv2
    with ExitStack() as stack:
        captures=[]
        if uploads:
            for i,uploaded in enumerate(uploads,1):
                # Unique tempfiles and guaranteed cleanup, including failures.
                temp=stack.enter_context(tempfile.TemporaryDirectory())
                suffix=Path(uploaded.name).suffix.lower()
                file=Path(temp)/f"input{suffix}"
                file.write_bytes(uploaded.getvalue())
                cap=cv2.VideoCapture(str(file))
                stack.callback(cap.release)
                if not cap.isOpened():
                    st.error(f"Video {i} could not be opened.")
                    run.interruption="At least one video could not be opened"
                else:
                    captures.append((f"cam-{i}",cap))
        else:
            cap=cv2.VideoCapture(camera_index)
            stack.callback(cap.release)
            if not cap.isOpened():
                st.error("Local camera could not be opened.")
                run.interrupt("Camera could not be opened")
                return
            captures.append(("local-camera",cap))
        slots=st.columns(min(len(captures),4)) if captures else []
        views=[col.empty() for col in slots]
        alerts=[col.empty() for col in slots]
        metrics=st.empty()
        sound_slot=st.empty()
        start=time.perf_counter()
        active=list(enumerate(captures))
        while active and time.perf_counter()-start<run.max_seconds and run.ended_at is None:
            for i,(camera,cap) in active[:]:
                ok,frame=cap.read()
                if not ok:
                    active.remove((i,(camera,cap)))
                    if not uploads: run.interrupt("Local camera disconnected")
                    alerts[i].warning("End of feed or camera disconnected.")
                    continue
                result=run.process(frame,camera)
                render_video_result(run,result,frame,views[i],metrics,alerts[i])
                sound_alert(run,sound_slot,sound)

def image_session(run,images,sound=False):
    import cv2
    import numpy as np
    view,metrics,alert=st.empty(),st.empty(),st.empty()
    sound_slot=st.empty()
    for i,raw in enumerate(images,1):
        frame=cv2.imdecode(np.frombuffer(raw,dtype=np.uint8),cv2.IMREAD_COLOR)
        if frame is None:
            st.warning(f"Image {i} could not be decoded.")
            continue
        result=run.process(frame,f"image-{i}")
        if result is None: break
        render_video_result(run,result,frame,view,metrics,alert)
        sound_alert(run,sound_slot,sound)

def browser_monitor(run,db,workspace,sound=False):
    import av
    from streamlit_webrtc import WebRtcMode,webrtc_streamer
    raw=setting("WPS_ICE_SERVERS")
    ice=json.loads(raw) if raw else [{"urls":["stun:stun.l.google.com:19302"]}]
    def callback(frame):
        img=frame.to_ndarray(format="bgr24")
        try:
            result=run.process(img,"browser-camera")
            if result is not None:
                img=annotate_frame(img,result)
            else:
                import cv2
                cv2.putText(img,"Monitoring ended - stop camera",(10,30),cv2.FONT_HERSHEY_SIMPLEX,.7,(0,0,255),2)
        except Exception:
            # Signal processing failure without echoing server credentials/paths.
            run.interrupt("Browser inference failed")
            import cv2
            cv2.putText(img,"Inference interrupted - finish session",(10,30),cv2.FONT_HERSHEY_SIMPLEX,.7,(0,0,255),2)
        out=av.VideoFrame.from_ndarray(img,format="bgr24")
        out.pts=frame.pts
        if frame.time_base is not None: out.time_base=frame.time_base
        return out
    ctx=webrtc_streamer(key=f"camera-{run.session_id}",mode=WebRtcMode.SENDRECV,
        rtc_configuration={"iceServers":ice},media_stream_constraints={"video":True,"audio":False},
        video_frame_callback=callback,async_processing=False)
    @st.fragment(run_every="2s")
    def live():
        render_metrics(run.snapshot())
        sound_alert(run,st.empty(),sound)
        if run.ended_at:
            st.warning("Processing ended. Stop the camera, then save the session.")
        if st.button("Finish and save session",disabled=ctx.state.playing,key=f"finish-{run.session_id}"):
            save_run(run,db,workspace)
            st.session_state.pop("browser_run",None)
            st.rerun()
    live()
    st.caption("Press Start on the camera, then Stop before saving. Video requires localhost or HTTPS; hosted networks may need TURN.")

def render_history(db,workspace):
    st.subheader("Saved monitoring sessions")
    if st.button("Refresh database history"):
        try:
            initialize_db(db)
            st.session_state.history=db.sessions(workspace)
        except StorageError as exc:
            st.error(str(exc))
    history=st.session_state.get("history",[])
    if not history:
        st.info("Refresh to load saved sessions.")
        return
    df=pd.DataFrame([dict(session=x["session_id"],source=x["source_mode"],started=x["started_at"],
                         tracks=x["summary"].get("total_workers_detected"),incidents=x["summary"].get("total_violations"),
                         compliance=pct(x["summary"].get("compliance_rate")),
                         coverage=pct(x["summary"].get("assessment_coverage"))) for x in history])
    st.dataframe(df,hide_index=True,use_container_width=True)
    by_id={s["session_id"]:s for s in history}
    sid=st.selectbox("View session",list(by_id),format_func=lambda i:f"{by_id[i]['started_at']} | {by_id[i]['source_mode']}")
    report(by_id[sid]["summary"],key="history")
    if st.button("Load violation events"):
        try:
            st.session_state.history_events=(sid,db.events(workspace,sid))
        except StorageError as exc:
            st.error(str(exc))
    if st.session_state.get("history_events",(None,))[0]==sid:
        events=st.session_state.history_events[1]
        if events:
            frame=pd.DataFrame(events)
            st.dataframe(frame,hide_index=True,use_container_width=True)
            st.download_button("Export incident events",frame.to_csv(index=False).encode(),"incidents.csv","text/csv")
        else:
            st.info("No recorded incidents.")
    if len(history)>1:
        st.subheader("Session comparison")
        before=st.selectbox("Baseline session",list(by_id),index=1,key="baseline")
        after=st.selectbox("Follow-up session",list(by_id),index=0,key="followup")
        comparison=compare_periods(by_id[before]["summary"],by_id[after]["summary"])
        a,b,c=st.columns(3)
        a.metric("Compliance delta",points(comparison["compliance_delta"]))
        b.metric("Coverage delta",points(comparison["coverage_delta"]))
        delta=comparison["event_rate_delta"]
        c.metric("Incidents / 100 observations delta","N/A" if delta is None else f"{delta:+.2f}")
        st.caption("Compare only equivalent inputs, model versions, and conditions. This is descriptive, not causal evidence.")

def app():
    st.set_page_config(page_title="Workplace Safety AI",page_icon="🛡️",layout="wide")
    st.title("Workplace Safety AI")
    st.caption("Vision-assisted monitoring · PPE evidence · incident history")
    try: db,workspace=database_setup()
    except StorageError as exc:
        st.error(str(exc)); st.stop()
    st.sidebar.header("Monitoring configuration")
    st.sidebar.info(f"Storage: {db.backend}; {'last check passed' if st.session_state.get('db_ready') else 'not checked'}")
    if st.sidebar.button("Test database connection"):
        try:
            initialize_db(db); st.sidebar.success("Connection and schema verified.")
        except StorageError as exc:
            st.session_state.db_ready=False
            st.sidebar.error(str(exc))
    if st.session_state.get("pending"):
        st.warning("A session has not been saved. Retry before starting another.")
        if st.button("Retry session save"):
            session,events=st.session_state.pending
            try:
                initialize_db(db); db.save_session(workspace,session,events)
                st.session_state.pop("pending"); st.session_state.pop("history",None)
                st.rerun()
            except StorageError as exc: st.error(str(exc))
    model_path=str(setting("WPS_YOLO_MODEL",ROOT/"models"/"ppe.pt" if (ROOT/"models"/"ppe.pt").exists() else ROOT/"yolov8n.pt"))
    if not Path(model_path).is_absolute(): model_path=str(ROOT/model_path)
    st.sidebar.caption(f"Model: {Path(model_path).name}")
    active_browser=st.session_state.get("browser_run")
    mode=st.sidebar.selectbox("Input",["Browser live camera","Video file","Multiple videos","Local webcam","Image uploads","Camera snapshot","Sample image folders"],
                              disabled=bool(active_browser))
    model_conf=st.sidebar.slider("Detector confidence",.10,.90,.35,.05,disabled=bool(active_browser))
    ppe_conf=st.sidebar.slider("PPE evidence confidence",.40,.95,.60,.05,disabled=bool(active_browser))
    iou=st.sidebar.slider("Detection NMS IoU",.10,.90,.45,.05,disabled=bool(active_browser))
    proximity=st.sidebar.slider("Image-space proximity (% frame diagonal)",1,20,5,disabled=bool(active_browser))/100
    duration=st.sidebar.slider("Maximum processing duration (seconds)",10,300,60,10,disabled=bool(active_browser))
    sound=st.sidebar.checkbox("Sound alert for new danger incidents",value=False,disabled=bool(active_browser))
    st.sidebar.caption("Proximity is a 2D screening heuristic, not a physical distance measurement.")
    if st.sidebar.button("Inspect model",disabled=bool(active_browser)):
        try: capabilities(load_detector(model_path,model_conf,iou))
        except Exception: st.error("Model cannot be loaded. Configure trusted local weights.")
    monitor,latest,history=st.tabs(["Monitor","Latest report","Saved history"])
    with monitor:
        st.warning("Prototype for human-assisted screening. Unknown or missing observations are not proof of safety.")
        if active_browser:
            capabilities(active_browser.pipeline.detector)
            try: browser_monitor(active_browser,db,workspace,sound)
            except Exception:
                st.error("Browser camera initialization failed. Check WebRTC dependencies and ICE configuration.")
                if st.button("Finish interrupted session"):
                    save_run(active_browser,db,workspace); st.session_state.pop("browser_run",None); st.rerun()
        else:
            uploads,images,index=[],[],0
            if mode in {"Video file","Multiple videos"}:
                multiple=mode=="Multiple videos"
                files=st.file_uploader("Video input",type=["mp4","avi","mov","mkv"],accept_multiple_files=multiple)
                uploads=(files or []) if multiple else ([files] if files else [])
                if len(uploads)>4: st.error("Select a maximum of four video files.")
            elif mode=="Local webcam":
                st.caption("Accesses a camera on the Python host, not a remote browser.")
                index=st.number_input("Camera index",min_value=0,max_value=20,value=0,step=1)
            elif mode=="Image uploads":
                files=st.file_uploader("Images",type=["jpg","jpeg","png","webp"],accept_multiple_files=True)
                images=[f.getvalue() for f in files]
            elif mode=="Camera snapshot":
                snapshot=st.camera_input("Capture a frame")
                if snapshot: images=[snapshot.getvalue()]
            elif mode=="Sample image folders":
                st.caption("Folder labels are never passed into inference.")
                limit=st.slider("Images per folder",1,50,10)
                for folder in ("safe","unsafe"):
                    images.extend(p.read_bytes() for p in sorted((ROOT/"WorkSafety"/folder).glob("*.jpg"))[:limit])
            can_start=not st.session_state.get("pending") and len(uploads)<=4 and (
                bool(uploads) if mode in {"Video file","Multiple videos"} else bool(images) if mode in {"Image uploads","Camera snapshot","Sample image folders"} else True)
            if st.button("Prepare live camera" if mode=="Browser live camera" else "Start monitoring",disabled=not can_start):
                try:
                    run=create_run(model_path,model_conf,iou,proximity,ppe_conf,mode,duration)
                    capabilities(run.pipeline.detector)
                except Exception:
                    st.error("Unable to load model. Verify trusted weights, dependencies and WPS_YOLO_MODEL.")
                else:
                    if mode=="Browser live camera":
                        st.session_state.browser_run=run
                        st.rerun()
                    try:
                        if mode in {"Image uploads","Camera snapshot","Sample image folders"}: image_session(run,images,sound)
                        else: video_session(run,uploads,index,sound)
                    except Exception:
                        run.interrupt("Input or inference interrupted")
                        st.error("Input or inference interrupted. Any processed results will be retained.")
                    save_run(run,db,workspace)
    with latest:
        if st.session_state.get("latest"):
            report(st.session_state.latest["summary"],st.session_state.get("recent_rows"),"latest")
        else: st.info("Complete a session to see the report.")
    with history:
        render_history(db,workspace)

if __name__=="__main__":
    app()
