"""Workplace Safety AI — public, anonymous, evidence-aware monitoring demo."""
from __future__ import annotations
from contextlib import ExitStack
import io
import json
import math
import os
from pathlib import Path
import struct
import tempfile
import time
import wave

import pandas as pd
import streamlit as st

from analytics.comparison import compare_periods
from core.detector import ConfiguredDetector, YoloDetector
from core.pipeline import SafetyPipeline
from core.session import MonitorRun
from core.schemas import RiskLevel
from core.public_limits import (
    MAX_SECONDS, MAX_FRAMES, MAX_IMAGES, MAX_HISTORY, MAX_PENDING,
    validate_uploads, fit_frame, decode_image,
)
from storage.database import Database, StorageError
from storage.export import summary_csv
from storage.visitor import visitor_scope

ROOT = Path(__file__).resolve().parent
SAMPLE_VIDEO = ROOT / "Video_Ready_With_Safety_Gear.mp4"
RULE_NAMES = {
    "R1_MACHINERY_PROXIMITY": "Machinery proximity",
    "R2_NO_HELMET": "Helmet not detected",
    "R3_NO_VEST": "Vest not detected",
}
MODE_HELP = {
    "Demo video": "Use the included safety-gear footage. No camera or upload is needed.",
    "Video upload": "Analyze one MP4, AVI, MOV or MKV file.",
    "Multiple videos": "Analyze up to 3 files as separate simulated feeds.",
    "Image uploads": "Analyze up to 12 images independently.",
    "Sample images": "Use repository sample images without treating folder labels as predictions.",
    "Browser live camera": "Start a live browser camera with permission. HTTPS and a working WebRTC connection are required.",
    "Camera snapshot": "Take a single photo using your device camera.",
    "Local webcam": "Use the Python host camera. Only available when explicitly enabled locally.",
}

def setting(key, default=None):
    if key in os.environ:
        return os.environ[key]
    try:
        return st.secrets.get(key, default)
    except Exception:
        return default

def pct(value):
    return "—" if value is None else f"{value:.1%}"

def points(value):
    return "—" if value is None else f"{value*100:+.1f} pp"

@st.cache_resource(show_spinner=False, max_entries=1)
def load_model(path):
    model=YoloDetector(path)
    model.load()
    return model

def create_run(model_path,confidence,iou,proximity,ppe_conf,mode,seconds):
    if not Path(model_path).is_file():
        raise ValueError("Missing trusted model weights")
    detector=ConfiguredDetector(load_model(model_path),confidence,iou)
    return MonitorRun(SafetyPipeline(detector,proximity,ppe_conf),mode,model_path,seconds)

def model_path():
    path=Path(str(setting("WPS_YOLO_MODEL") or (
        ROOT/"models"/"ppe.pt" if (ROOT/"models"/"ppe.pt").exists() else ROOT/"yolov8n.pt")))
    return path if path.is_absolute() else ROOT/path

def configure_database():
    """A configured-but-invalid URL never prevents public use or silently falls back."""
    url=str(setting("DATABASE_URL", "") or "").strip()
    scope=visitor_scope(st.session_state)
    try:
        return Database(url or None, ROOT/"results"/"workplace.sqlite3"),scope,None
    except (StorageError, ValueError):
        return None,scope,"Database configuration is unavailable. Monitoring and report downloads still work."

def ensure_database(db):
    if db is None:
        raise StorageError("Database is unavailable.")
    if not st.session_state.get("db_ready"):
        db.initialize()
        st.session_state.db_ready=True

def store_result(run, db, scope, save_requested):
    session=run.finish()
    summary=session["summary"]
    if not summary.get("frames_processed"):
        st.warning("No frames were processed. Check the selected input and try again.")
        return False
    st.session_state.latest=session
    st.session_state.recent_rows=run.recent_rows()
    entry=dict(session=session,events=list(run.events),saved=False)
    reports=st.session_state.setdefault("visitor_reports",{})
    reports[session["session_id"]]=entry
    while len(reports)>MAX_HISTORY:
        reports.pop(next(iter(reports)))
    if not save_requested:
        st.success("Analysis finished. Your report is available in this tab.")
        return True
    pending=st.session_state.setdefault("pending_reports",{})
    try:
        ensure_database(db)
        db.save_session(scope,session,entry["events"])
        entry["saved"]=True
        pending.pop(session["session_id"],None)
        st.success(f"Analysis finished. Metadata saved to {db.backend}.")
    except StorageError:
        st.session_state.db_ready=False
        if len(pending)<MAX_PENDING:
            pending[session["session_id"]]=entry
            st.warning("Database save failed. Your report is available in this tab; you can retry from Saved history.")
        else:
            st.warning("Database save failed and the retry queue is full. Export this report before closing the tab.")
    return True

def retry_saves(db,scope):
    pending=st.session_state.get("pending_reports",{})
    if not pending:
        return
    st.warning(f"{len(pending)} report(s) are waiting to be saved. You can still analyze new inputs.")
    if st.button("Retry database saves",disabled=db is None):
        try:
            ensure_database(db)
            for sid,entry in list(pending.items()):
                db.save_session(scope,entry["session"],entry["events"])
                entry["saved"]=True
                pending.pop(sid,None)
            st.success("Pending reports saved.")
        except StorageError:
            st.session_state.db_ready=False
            st.error("Database is still unavailable. Reports remain in this tab.")

def capabilities(detector):
    classes=set(detector.available_classes())
    with st.container(border=True):
        st.markdown("**Model coverage**")
        cols=st.columns(4)
        for col,name in zip(cols,("person","helmet","vest","machinery")):
            col.metric(name.title(), "Available" if name in classes else "Unavailable")
        if not {"person","helmet","vest","machinery"}.issubset(classes):
            st.caption("Incomplete class coverage: unsupported checks are Unknown, not Safe.")

def verdict_message(summary):
    status=summary.get("session_verdict")
    if status:
        text=f"{status} — {summary.get('session_reason','')}"
        if status=="Unsafe": st.error(text)
        elif status in {"Warning","Inconclusive"}: st.warning(text)
        else: st.success(text)
    if summary.get("interruption"): st.warning(summary["interruption"])
    if summary.get("stop_reason"): st.caption(summary["stop_reason"])

def render_metrics(summary, *, initial=False, verdict=True):
    values=(
        ("Worker tracks","—" if initial else summary.get("total_workers_detected",0)),
        ("New incidents","—" if initial else summary.get("total_violations",0)),
        ("Observed compliance",pct(summary.get("compliance_rate"))),
        ("Full check coverage",pct(summary.get("assessment_coverage"))),
    )
    for col,(name,value) in zip(st.columns(4),values):
        with col.container(border=True):
            st.metric(name,value)
    if not initial and verdict:
        verdict_message(summary)
    if not initial:
        st.caption(f"{summary.get('frames_processed',0)} frames · {summary.get('person_observations',0)} observations · "
                   f"{summary.get('total_unknown_assessments',0)} unknown assessments")

def report(summary, rows=None, key="latest"):
    render_metrics(summary)
    st.subheader("PPE evidence")
    for col,label,field in zip(st.columns(4),("Helmet observed","Helmet coverage","Vest observed","Vest coverage"),
                               ("helmet_compliance_rate","helmet_check_coverage","vest_compliance_rate","vest_check_coverage")):
        col.metric(label,pct(summary.get(field)))
    st.caption("PPE observation rates only use known checks. Coverage shows how much was verifiable.")
    left,right=st.columns(2)
    with left:
        with st.container(border=True):
            st.markdown("**Incident breakdown**")
            dist=summary.get("violation_distribution",{})
            if dist:
                st.bar_chart(pd.DataFrame({"Incident":[RULE_NAMES.get(k,k) for k in dist],"Count":list(dist.values())}),
                             x="Incident",y="Count",horizontal=True)
            else:
                st.caption("No incidents recorded.")
    with right:
        with st.container(border=True):
            st.markdown("**Observed compliance over time (%)**")
            series=summary.get("compliance_trend",[])
            if series:
                st.line_chart(pd.DataFrame({"Sample":range(1,len(series)+1),"Compliance":[v for _,v in series]}).set_index("Sample"))
            else:
                st.caption("No verifiable compliance trend.")
    scores=summary.get("score_trend",[])
    if scores:
        with st.expander("Safety score trend"):
            st.line_chart(pd.DataFrame({"Sample":range(1,len(scores)+1),"Score":[v for _,v in scores]}).set_index("Sample"))
    omitted=summary.get("omitted_incident_details",0)
    if omitted:
        st.caption(f"{omitted} additional incident details exceeded the storage limit; summary counts include them.")
    if rows:
        st.subheader("Person assessments")
        df=pd.DataFrame(rows)
        statuses=st.multiselect("Filter by status",sorted(df.status.unique()),key=f"filter-{key}")
        st.dataframe(df[df.status.isin(statuses)] if statuses else df,hide_index=True,use_container_width=True)
        st.download_button("Download assessments CSV",df.to_csv(index=False).encode(),"assessments.csv","text/csv",key=f"rows-{key}")
    st.download_button("Download summary CSV",summary_csv(summary),"summary.csv","text/csv",key=f"export-{key}",type="primary")

def beep():
    out=io.BytesIO()
    with wave.open(out,"wb") as audio:
        audio.setparams((1,2,16000,0,"NONE","not compressed"))
        audio.writeframes(b"".join(struct.pack("<h",int(5000*math.sin(2*math.pi*650*i/16000)*min(1,i/200,(3000-i)/200))) for i in range(3000)))
    return out.getvalue()

def sound_alert(run,slot,enabled):
    if not enabled: return
    with run.lock:
        count=sum(run.analytics.event_counts[r] for r in ("R1_MACHINERY_PROXIMITY","R2_NO_HELMET"))
    if count>st.session_state.get("beep-"+run.session_id,0):
        st.session_state["beep-"+run.session_id]=count
        slot.audio(beep(),format="audio/wav",autoplay=True)

def render_video_result(run,result,frame,slot,status):
    from core.overlay import annotate_frame
    annotated=annotate_frame(frame,result)
    slot.image(annotated,channels="BGR",caption=f"{result.camera_id} · Inference {result.fps:.1f} FPS",use_container_width=True)
    if any(a.risk_level==RiskLevel.DANGER for a in result.assessments): status.error("Potential danger observed. Review the frame.")
    elif any(a.risk_level==RiskLevel.WARNING for a in result.assessments): status.warning("Potential PPE violation observed.")
    elif not result.assessments or any(a.status=="Unknown" for a in result.assessments): status.warning("No worker or incomplete check evidence.")
    else: status.success("Observed checks passed; not a safety certification.")
    return annotated

@st.cache_data(show_spinner=False, max_entries=1)
def sample_preview():
    import cv2
    cap=cv2.VideoCapture(str(SAMPLE_VIDEO))
    try:
        ok,frame=cap.read()
        return fit_frame(frame) if ok else None
    finally:
        cap.release()

def video_session(run,uploads,camera_index,sound=False,demo=False):
    import cv2
    with ExitStack() as stack:
        sources=[]
        if demo:
            sources=[("demo-camera",str(SAMPLE_VIDEO))]
        elif uploads:
            for i,uploaded in enumerate(uploads,1):
                temp=stack.enter_context(tempfile.TemporaryDirectory())
                suffix=Path(uploaded.name).suffix.lower()
                suffix=suffix if suffix in {".mp4",".avi",".mov",".mkv"} else ".mp4"
                file=Path(temp)/("input"+suffix)
                file.write_bytes(uploaded.getbuffer())
                sources.append((f"camera-{i}",str(file)))
        else:
            sources=[("local-camera",int(camera_index))]
        captures=[]
        for label,source in sources:
            cap=cv2.VideoCapture(source)
            stack.callback(cap.release)
            if cap.isOpened():
                captures.append((label,cap))
            else:
                run.interruption=f"One input could not be opened ({label})."
        if not captures:
            run.interrupt("No video source could be opened.")
            return None
        cols=st.columns(len(captures))
        views=[c.empty() for c in cols]
        statuses=[c.empty() for c in cols]
        progress=st.progress(0,text="Processing video frames…")
        sound_slot=st.empty()
        started=time.perf_counter()
        active=list(enumerate(captures))
        last_display={}
        last_frame=None
        while active and run.ended_at is None:
            for i,(camera,cap) in active[:]:
                ok,frame=cap.read()
                if not ok:
                    active.remove((i,(camera,cap)))
                    if isinstance(sources[0][1],int): run.interrupt("Local camera disconnected.")
                    continue
                frame=fit_frame(frame)
                result=run.process(frame,camera)
                if result is None: break
                now=time.perf_counter()
                if now-last_display.get(i,0)>.30:
                    last_frame=render_video_result(run,result,frame,views[i],statuses[i])
                    last_display[i]=now
                    ratio=min(1,max((now-started)/run.max_seconds,run.analytics.frames/run.max_frames))
                    progress.progress(ratio,text=f"Processed {run.analytics.frames} frames")
                    sound_alert(run,sound_slot,sound)
        progress.progress(1,text=f"Analysis finished · {run.analytics.frames} frames")
        return last_frame

def image_session(run,images,sound=False):
    view,status=st.empty(),st.empty()
    progress=st.progress(0,text="Analyzing images…")
    sound_slot=st.empty()
    last_frame=None
    for i,raw in enumerate(images,1):
        try: frame=decode_image(raw)
        except Exception:
            run.interruption="One or more images could not be decoded or exceeded the size limit."
            st.warning(f"Image {i} skipped: invalid or too large.")
            continue
        result=run.process(frame,f"image-{i}")
        if result is None: break
        last_frame=render_video_result(run,result,frame,view,status)
        progress.progress(i/len(images),text=f"Processed image {i} of {len(images)}")
        sound_alert(run,sound_slot,sound)
    progress.progress(1,text=f"Analysis finished · {run.analytics.frames} images")
    return last_frame

def browser_monitor(run,db,scope):
    import av
    import cv2
    from core.overlay import annotate_frame
    from streamlit_webrtc import WebRtcMode,webrtc_streamer
    raw=setting("WPS_ICE_SERVERS")
    ice=json.loads(raw) if raw else [{"urls":["stun:stun.l.google.com:19302"]}]
    def callback(frame):
        img=fit_frame(frame.to_ndarray(format="bgr24"))
        try:
            result=run.process(img,"browser-camera")
            if result is not None:
                img=annotate_frame(img,result)
            else:
                cv2.putText(img,"Analysis ended - stop camera",(12,30),cv2.FONT_HERSHEY_SIMPLEX,.65,(0,0,255),2)
        except Exception:
            run.interrupt("Browser inference interrupted.")
            cv2.putText(img,"Inference interrupted",(12,30),cv2.FONT_HERSHEY_SIMPLEX,.65,(0,0,255),2)
        out=av.VideoFrame.from_ndarray(img,format="bgr24")
        out.pts=frame.pts
        if frame.time_base is not None: out.time_base=frame.time_base
        return out
    st.caption("Start the camera below. Stop it before finishing the report; your browser controls permission.")
    ctx=webrtc_streamer(key=f"camera-{run.session_id}",mode=WebRtcMode.SENDRECV,
        rtc_configuration={"iceServers":ice},
        media_stream_constraints={"video":{"width":{"ideal":640},"height":{"ideal":480},"frameRate":{"ideal":10,"max":15}},"audio":False},
        video_frame_callback=callback,async_processing=False)
    @st.fragment(run_every="2s")
    def live():
        render_metrics(run.snapshot())
        sound_alert(run,st.empty(),run.sound_enabled)
        if run.ended_at: st.info("Analysis ended. Use the camera Stop control, then finish.")
        if st.button("Finish session",disabled=ctx.state.playing,key=f"finish-{run.session_id}",type="primary"):
            store_result(run,db,scope,run.save_metadata)
            st.session_state.pop("camera_run",None)
            st.rerun()
    live()

def render_history(db,scope):
    st.subheader("Your reports")
    st.caption("Only reports from this browser tab are shown. No account or shared workspace is required. Download reports before closing the tab.")
    retry_saves(db,scope)
    reports=st.session_state.get("visitor_reports",{})
    if db is not None and st.button("Refresh saved reports"):
        try:
            ensure_database(db)
            for s in reversed(db.sessions(scope,limit=MAX_HISTORY)):
                reports.setdefault(s["session_id"],dict(session=s,events=None,saved=True))
            while len(reports)>MAX_HISTORY:
                reports.pop(next(iter(reports)))
            st.session_state.visitor_reports=reports
        except StorageError:
            st.session_state.db_ready=False
            st.warning("Saved history is unavailable. Reports from this tab are still accessible.")
    if not reports:
        st.info("Complete an analysis to see your private reports here.")
        return
    items=list(reversed(list(reports.values())))
    st.dataframe(pd.DataFrame([{
        "Source":e["session"]["source_mode"],"Time (UTC)":e["session"]["started_at"][:19].replace("T"," "),
        "Tracks":e["session"]["summary"].get("total_workers_detected",0),
        "Incidents":e["session"]["summary"].get("total_violations",0),
        "Compliance":pct(e["session"]["summary"].get("compliance_rate")),
        "Storage":"Saved" if e["saved"] else "This tab",
    } for e in items]),hide_index=True,use_container_width=True)
    ids=list(reversed(reports))
    sid=st.selectbox("Choose a report",ids,format_func=lambda x: f"{reports[x]['session']['source_mode']} · {reports[x]['session']['started_at'][:19].replace('T',' ')} UTC")
    entry=reports[sid]
    report(entry["session"]["summary"],key="history")
    if entry["events"] is None and db is not None and st.button("Load incident details"):
        try:
            entry["events"]=db.events(scope,sid,limit=1000)
        except StorageError: st.warning("Incident details could not be loaded.")
    if entry["events"]:
        from dataclasses import asdict,is_dataclass
        raw=[asdict(e) if is_dataclass(e) else dict(e) for e in entry["events"]]
        for row in raw:
            if hasattr(row.get("severity"),"value"): row["severity"]=row["severity"].value
            if hasattr(row.get("timestamp"),"isoformat"): row["timestamp"]=row["timestamp"].isoformat()
        df=pd.DataFrame(raw)
        st.subheader("Incident details")
        st.dataframe(df,hide_index=True,use_container_width=True)
        st.download_button("Download incidents CSV",df.to_csv(index=False).encode(),"incidents.csv","text/csv",key="incident-export")
    if len(ids)>1:
        with st.expander("Compare two reports"):
            a=st.selectbox("Baseline",ids,index=1,key="baseline",format_func=lambda x: reports[x]["session"]["started_at"][:19])
            b=st.selectbox("Follow-up",ids,index=0,key="followup",format_func=lambda x: reports[x]["session"]["started_at"][:19])
            delta=compare_periods(reports[a]["session"]["summary"],reports[b]["session"]["summary"])
            cols=st.columns(3)
            cols[0].metric("Compliance change",points(delta["compliance_delta"]))
            cols[1].metric("Coverage change",points(delta["coverage_delta"]))
            rate=delta["event_rate_delta"]
            cols[2].metric("Incidents / 100 obs. change","—" if rate is None else f"{rate:+.2f}")
            st.caption("Compare similar inputs and conditions. These are descriptive results, not proof of causal improvement.")

def app():
    st.set_page_config(page_title="Workplace Safety AI",page_icon="🛡️",layout="wide",initial_sidebar_state="collapsed")
    db,scope,db_error=configure_database()
    path=model_path()
    active=st.session_state.get("camera_run")
    st.title("Workplace Safety AI")
    st.caption("Public computer-vision demo · No sign-in required")
    if db_error: st.warning(db_error)
    top_left,top_right=st.columns([2,1])
    with top_left:
        st.markdown("Analyze workplace footage for worker, PPE and machinery evidence.")
    with top_right:
        st.caption("Report storage")
        st.markdown("**"+(
            "Neon PostgreSQL • "+("verified" if st.session_state.get("db_ready") else "configured")
            if db and db.url else "Session / local SQLite" if db else "Session only"
        )+"**")
    if db and not db.url: st.caption("Neon is not configured. Reports can be exported; local storage may reset on Streamlit Cloud.")
    st.sidebar.header("Analysis settings")
    st.sidebar.caption(f"Model: {path.name}")
    duration=st.sidebar.slider("Maximum session duration (seconds)",10,MAX_SECONDS,30,10,disabled=bool(active))
    sound=st.sidebar.checkbox("Sound alerts",value=False,disabled=bool(active))
    with st.sidebar.expander("Advanced detection settings"):
        conf=st.slider("Detection confidence",.10,.90,.35,.05,disabled=bool(active))
        ppe_conf=st.slider("PPE evidence confidence",.40,.95,.60,.05,disabled=bool(active))
        iou=st.slider("NMS overlap threshold",.10,.90,.45,.05,disabled=bool(active))
        proximity=st.slider("Proximity (% frame diagonal)",1,20,5,disabled=bool(active))/100
        st.caption("Image-space proximity is not physical distance.")
        if st.button("Inspect model",disabled=bool(active)):
            try: capabilities(load_model(str(path)))
            except Exception: st.warning("Model could not be loaded.")
    st.sidebar.caption(f"Public demo limits: {MAX_SECONDS}s, {MAX_FRAMES} processed frames per run.")
    monitor,latest,history=st.tabs(["Monitor","Latest report","Saved history"])
    with monitor:
        if path.name=="yolov8n.pt":
            st.info("The bundled general-purpose model does not have helmet or vest classes. PPE checks remain Unknown until a validated PPE model is configured.")
        if active:
            if st.button("Cancel camera session",key="cancel_camera",help="Only use after stopping the camera. Unsaved frames will not be stored."):
                active.finish()
                st.session_state.pop("camera_run",None)
                st.rerun()
            capabilities(active.pipeline.detector)
            try:
                browser_monitor(active,db,scope)
            except Exception:
                st.warning("Live camera is unavailable. Check camera permission and network setup, or use a video or snapshot instead.")
                if st.button("Close interrupted camera session"):
                    active.interrupt("Browser camera could not initialize.")
                    store_result(active,db,scope,active.save_metadata)
                    st.session_state.pop("camera_run",None)
                    st.rerun()
        else:
            left,right=st.columns([1,1.35],gap="large")
            with left:
                with st.container(border=True):
                    st.subheader("Choose an input")
                    options=(["Demo video"] if SAMPLE_VIDEO.is_file() else [])+["Video upload","Image uploads","Multiple videos","Browser live camera","Camera snapshot"]
                    if (ROOT/"WorkSafety").exists(): options.append("Sample images")
                    if setting("WPS_ENABLE_LOCAL_CAMERA")=="1": options.append("Local webcam")
                    mode=st.selectbox("Input source",options)
                    st.caption(MODE_HELP[mode])
                    uploads,images,index=[],[],0
                    error=None
                    if mode in {"Video upload","Multiple videos"}:
                        multiple=mode=="Multiple videos"
                        files=st.file_uploader("Select video files",type=["mp4","avi","mov","mkv"],accept_multiple_files=multiple)
                        uploads=(files or []) if multiple else ([files] if files else [])
                        error=validate_uploads(uploads,"video")
                        st.caption("30 MB per file; maximum 3 files and 60 MB combined.")
                    elif mode=="Image uploads":
                        files=st.file_uploader("Select photos",type=["jpg","jpeg","png","webp"],accept_multiple_files=True)
                        error=validate_uploads(files,"image")
                        if not error: images=[f.getvalue() for f in files]
                        st.caption("12 images maximum; 5 MB each.")
                    elif mode=="Camera snapshot":
                        shot=st.camera_input("Take a photo")
                        if shot:
                            error=validate_uploads([shot],"image")
                            if not error: images=[shot.getvalue()]
                    elif mode=="Sample images":
                        n=st.slider("Sample images per folder",1,MAX_IMAGES//2,3)
                        for folder in ("safe","unsafe"):
                            images.extend(p.read_bytes() for p in sorted((ROOT/"WorkSafety"/folder).glob("*.jpg"))[:n] if p.stat().st_size<=5*1024*1024)
                    elif mode=="Local webcam":
                        index=st.number_input("Camera index",min_value=0,max_value=10,value=0,step=1)
                    if error: st.warning(error)
                    queue_full=len(st.session_state.get("pending_reports",{}))>=MAX_PENDING
                    save_metadata=st.checkbox("Save report metadata to database",value=False,disabled=db is None or queue_full)
                    save_metadata=bool(save_metadata and db is not None and not queue_full)
                    st.caption("Optional. Only summary and incident metadata are saved, not images or videos. Reports are isolated to this tab.")
                    if queue_full: st.caption("Retry failed saves in Saved history before saving more reports.")
                    if not path.is_file(): st.error("Configured model file is missing. The app owner must provide trusted weights.")
                    can_start=(not error and path.is_file() and (
                        bool(uploads) if mode in {"Video upload","Multiple videos"} else bool(images) if mode in {"Image uploads","Camera snapshot","Sample images"} else True))
                    if mode in {"Image uploads","Camera snapshot","Sample images"} and not images and not error: st.caption("Add at least one image to begin.")
                    start=st.button("Prepare live camera" if mode=="Browser live camera" else "Start analysis",type="primary",use_container_width=True,disabled=not can_start)
                    st.caption("Use only footage you have permission to analyze.")
            with right:
                with st.container(border=True):
                    st.subheader("Preview")
                    preview=st.session_state.get("last_preview")
                    if preview is not None:
                        st.image(preview,channels="BGR",caption="Most recent annotated frame",use_container_width=True)
                    elif mode=="Demo video":
                        try:
                            preview=sample_preview()
                            if preview is not None: st.image(preview,channels="BGR",caption="Bundled demo — original frame",use_container_width=True)
                            else: st.info("Demo footage is ready for analysis.")
                        except Exception: st.info("Demo footage is ready for analysis.")
                    else:
                        st.info("Select an input, then start analysis to see annotated frames here.")
                    st.caption("Detection boxes and risk status appear during analysis.")
            if start:
                try:
                    with st.spinner("Loading detection model…"):
                        run=create_run(str(path),conf,iou,proximity,ppe_conf,mode,duration)
                    run.save_metadata=save_metadata
                    run.sound_enabled=sound
                    if mode=="Browser live camera":
                        st.session_state.camera_run=run
                        st.rerun()
                    capabilities(run.pipeline.detector)
                    if mode in {"Image uploads","Camera snapshot","Sample images"}:
                        frame=image_session(run,images,sound)
                    else:
                        frame=video_session(run,uploads,index,sound,demo=mode=="Demo video")
                    if frame is not None: st.session_state.last_preview=frame
                    store_result(run,db,scope,save_metadata)
                except Exception:
                    if "run" in locals():
                        run.interrupt("Input or inference interrupted.")
                        store_result(run,db,scope,save_metadata)
                    else: st.error("Model could not load. Check the deployment dependencies and trusted model weights.")
            st.subheader("Most recent analysis")
            current=st.session_state.get("latest")
            if current:
                st.caption(f"{current['source_mode']} · {current['started_at'][:19].replace('T',' ')} UTC")
            render_metrics(current["summary"] if current else {},initial=not current)
        st.caption("Human-assisted screening only. Unknown or missing observations do not establish safety.")
    with latest:
        current=st.session_state.get("latest")
        if current:
            st.subheader("Latest analysis")
            report(current["summary"],st.session_state.get("recent_rows"),"latest")
        else:
            st.info("Run an analysis to see metrics and download your report.")
    with history:
        render_history(db,scope)

if __name__=="__main__":
    app()
