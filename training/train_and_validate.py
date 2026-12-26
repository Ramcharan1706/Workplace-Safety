"""Train on the supplied annotated data and report validation/test metrics.

Only use authorized datasets/weights. No training results are fabricated.
"""
import argparse
import json
from pathlib import Path

def main():
    from ultralytics import YOLO
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",required=True,help="YOLO dataset YAML with independent test split")
    parser.add_argument("--base",default="yolov8n.pt",help="trusted pretrained model")
    parser.add_argument("--epochs",type=int,default=80)
    parser.add_argument("--imgsz",type=int,default=640)
    parser.add_argument("--device",default="cpu",help="cpu or GPU device index")
    parser.add_argument("--output",default="results/model_validation.json")
    parser.add_argument("--eval-only",help="trusted trained weights; skip training")
    args=parser.parse_args()
    if args.eval_only:
        model=YOLO(args.eval_only)
        best=args.eval_only
    else:
        model=YOLO(args.base)
        model.train(data=args.data,epochs=args.epochs,imgsz=args.imgsz,device=args.device,project="runs/pps",name="ppe")
        best=str(Path(model.trainer.best))
        model=YOLO(best)
    metrics=model.val(data=args.data,split="test",imgsz=args.imgsz,device=args.device)
    result={"weights":Path(best).name,"data":Path(args.data).name,"split":"test",
            "mAP50":float(metrics.box.map50),"mAP50_95":float(metrics.box.map),
            "precision":float(metrics.box.mp),"recall":float(metrics.box.mr),
            "per_class_mAP50_95":list(map(float,metrics.box.maps)),
            "class_names":model.names,"speed_ms":metrics.speed}
    output=Path(args.output); output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,indent=2,allow_nan=False))
    print(f"Results: {output}\nModel: {best}")

if __name__=="__main__":
    main()
