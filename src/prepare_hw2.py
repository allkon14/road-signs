"""Local dataset workflow. Does not download images or generate annotations.

Run with the project's .venv Python. See КАК_СОБРАТЬ_ДАТАСЕТ.txt.
"""
import argparse
import hashlib
import json
import os
import random
import shutil
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1]/".mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"kaggle"))
from cv_pipeline import NAMES, audit_dataset, draw_boxes, file_hash, read_yolo, write_json

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def read_list(path):
    return {line.strip() for line in Path(path).read_text(encoding="utf-8-sig").splitlines() if line.strip() and not line.startswith("#")} if Path(path).exists() else set()


def register(root=ROOT):
    """Prepare uniquely named images for annotation, preserving capture provenance."""
    config = load_json(root/"sources.json")["groups"]
    records, used_names = [], set()
    destination = root/"work"/"annotation_input"/"images"
    destination.mkdir(parents=True, exist_ok=True)
    for folder in sorted((root/"work"/"raw").iterdir()):
        if not folder.is_dir():
            continue
        paths = sorted(p for p in folder.rglob("*") if p.suffix.lower() in EXTENSIONS)
        if not paths:
            continue
        if folder.name not in config:
            raise ValueError(f"Опиши папку {folder.name} в sources.json")
        source = config[folder.name]
        photo_metadata = {}
        if source.get("metadata_file"):
            entries = load_json(root/source["metadata_file"])
            photo_metadata = {x["local_name"]:x for x in entries}
        for path in paths:
            name = folder.name+"__"+"__".join(path.relative_to(folder).parts)
            if name in used_names:
                raise ValueError(f"Повторяется имя: {name}")
            used_names.add(name)
            extra = photo_metadata.get(path.name)
            if source.get("metadata_file") and not extra:
                raise ValueError(f"Нет provenance для {path.name}. Не переименовывай скачанные фото до регистрации.")
            group = extra["source_group"] if extra else source.get("source_group", folder.name)
            allowed = source.get("allowed_splits", ["train", "val", "test"])
            origin = source.get("annotation_origin", "human_manual")
            if origin not in {"human_manual", "human_verified_preannotation"}:
                raise ValueError(f"Неверный annotation_origin для ручной части: {origin}")
            if origin != "human_manual":
                allowed = [x for x in allowed if x != "test"]
            if extra and (not extra.get("artist") or "unknown" in extra["artist"].lower()):
                allowed = ["train"]
            target = destination/name
            with Image.open(path) as image:
                orientation = image.getexif().get(274, 1)
                if orientation not in (None, 1):
                    corrected = ImageOps.exif_transpose(image).convert("RGB")
                    if target.exists():
                        raise ValueError(f"Для EXIF-поворота используй чистую annotation_input: {target}")
                    corrected.save(target, quality=95)
                    transform = "EXIF orientation normalised before annotation"
                else:
                    if target.exists() and file_hash(target) != file_hash(path):
                        raise ValueError(f"Старый annotation_input отличается от raw: {target}")
                    if not target.exists():
                        shutil.copy2(path, target)
                    transform = "none"
            records.append({"annotation_name":name, "image":str(target.relative_to(root).as_posix()),
                            "original_raw":str(path.relative_to(root).as_posix()), "sha256":file_hash(target),
                            "group_id":group, "annotation_origin":origin, "allowed_splits":allowed,
                            "fixed_split":source.get("fixed_split"), "source_url":extra.get("file_page") if extra else source.get("source_url", "own capture"),
                            "artist":extra.get("artist") if extra else source.get("artist", "own"),
                            "capture_date":extra.get("capture_date") if extra else source.get("capture_date"),
                            "license":extra.get("license") if extra else source.get("license", "own capture"),
                            "license_url":extra.get("license_url") if extra else source.get("license_url"),
                            "image_transform":transform})
    if not records:
        raise ValueError("Сначала положи выбранные изображения в work/raw/<источник>/")
    stale = [p.name for p in destination.iterdir() if p.suffix.lower() in EXTENSIONS and p.name not in used_names]
    if stale:
        raise ValueError(f"В annotation_input остались старые файлы: {stale[:5]}. Не смешивай версии набора; для отклонения используй work/rejected.txt.")
    write_json(root/"work"/"source_manifest.json", {"classes":NAMES, "items":records})
    with zipfile.ZipFile(root/"work"/"annotation_input.zip", "w", compression=zipfile.ZIP_STORED) as archive:
        for row in records:
            archive.write(root/row["image"], row["annotation_name"])
    print(f"Зарегистрировано {len(records)} кадров. Для CVAT: work/annotation_input.zip")


def import_yolo(archive_path, root=ROOT, replace=False):
    """Import CVAT YOLO/Ultralytics export; remap classes by names, never by guess."""
    manifest = load_json(root/"work"/"source_manifest.json")["items"]
    approved_negative = read_list(root/"work"/"reviewed_negatives.txt")
    output = root/"work"/"annotations"
    (output/"images").mkdir(parents=True, exist_ok=True)
    (output/"labels").mkdir(parents=True, exist_ok=True)
    imported, pending = 0, []
    with zipfile.ZipFile(archive_path) as archive:
        names = archive.namelist()
        configs = [x for x in names if Path(x).name in {"data.yaml", "dataset.yaml"}]
        object_names = [x for x in names if Path(x).name == "obj.names"]
        if len(configs) == 1:
            raw = yaml.safe_load(archive.read(configs[0]).decode("utf-8-sig"))["names"]
            class_names = [raw[i] if i in raw else raw[str(i)] for i in range(len(raw))] if isinstance(raw,dict) else raw
        elif len(object_names) == 1:
            class_names = [x.strip() for x in archive.read(object_names[0]).decode("utf-8-sig").splitlines() if x.strip()]
        else:
            raise ValueError("Экспорт должен содержать один data.yaml или obj.names с именами классов")
        if set(class_names) != set(NAMES) or len(class_names) != 4:
            raise ValueError(f"В CVAT нужны именно эти четыре имени: {NAMES}. Получено: {class_names}")
        label_members = defaultdict(list)
        stems = {Path(x["annotation_name"]).stem for x in manifest}
        for name in names:
            if Path(name).suffix.lower() == ".txt" and Path(name).stem in stems:
                label_members[Path(name).stem].append(name)
        if any(len(x)>1 for x in label_members.values()):
            raise ValueError("В архиве повторяются метки одного кадра")
        for row in manifest:
            name, stem = row["annotation_name"], Path(row["annotation_name"]).stem
            if stem in label_members:
                text = archive.read(label_members[stem][0]).decode("utf-8-sig")
                lines = []
                for line in text.splitlines():
                    if not line.strip():
                        continue
                    fields = line.split()
                    if len(fields) != 5:
                        raise ValueError(f"Нужна детекция прямоугольниками, не сегментация: {name}")
                    cls = float(fields[0])
                    if not cls.is_integer() or not 0 <= int(cls) < len(class_names):
                        raise ValueError(f"Неверный исходный class_id: {name}")
                    lines.append(str(NAMES.index(class_names[int(cls)]))+" "+" ".join(fields[1:]))
                content = "\n".join(lines)+( "\n" if lines else "")
            elif name in approved_negative:
                content = ""
            else:
                pending.append(name)
                continue
            label = output/"labels"/(stem+".txt")
            if label.exists() and label.read_text(encoding="utf-8") != content and not replace:
                raise ValueError(f"Метка уже существует и отличается: {name}. Сделай копию, затем явно используй --replace.")
            label.write_text(content, encoding="utf-8")
            read_yolo(label)
            shutil.copy2(root/row["image"], output/"images"/name)
            imported += 1
    write_json(root/"work"/"import_status.json", {"imported":imported, "pending_missing_labels":pending})
    print(f"Импортировано {imported}; без TXT и без подтверждения negative: {len(pending)}")


def collect(root=ROOT):
    items, pending, problems = [], [], []
    rejected = read_list(root/"work"/"rejected.txt")
    seen_names, seen_hashes = set(), set()
    manifest = load_json(root/"work"/"source_manifest.json")["items"]
    for row in manifest:
        name = row["annotation_name"]
        if name in seen_names:
            raise ValueError(f"Повтор в source_manifest: {name}")
        seen_names.add(name)
        if name in rejected:
            continue
        image = root/"work"/"annotations"/"images"/name
        label = root/"work"/"annotations"/"labels"/(Path(name).stem+".txt")
        if not label.exists():
            pending.append(name)
            continue
        if not image.exists() or file_hash(image) != row["sha256"]:
            problems.append(f"Не совпадает изображение и исходный SHA: {name}")
            continue
        digest = file_hash(image)
        if digest in seen_hashes:
            problems.append(f"Точный дубликат: {name}")
            continue
        seen_hashes.add(digest)
        items.append({**row, "path":image, "label_path":label, "rows":read_yolo(label), "sha256":digest})
    excluded = read_list(root/"ready_train"/"exclude.txt")
    provenance = {Path(x["image_file"]).name:x for x in [json.loads(line) for line in (root/"ready_train"/"provenance.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]}
    for image in sorted((root/"ready_train"/"images").glob("*.jpg")):
        if image.name in excluded:
            continue
        label = root/"ready_train"/"labels"/(image.stem+".txt")
        digest = file_hash(image)
        if digest in seen_hashes:
            problems.append(f"Дубликат между ручной и готовой частью: {image.name}")
            continue
        seen_hashes.add(digest)
        source = provenance[image.name]
        if digest != source["sha256"]:
            problems.append(f"Готовый исходный кадр изменился: {image.name}")
        items.append({"annotation_name":image.name, "path":image, "label_path":label, "rows":read_yolo(label),
                      "sha256":digest, "group_id":source["source_video_group"], "annotation_origin":"existing",
                      "allowed_splits":["train"], "fixed_split":"train", "source_url":source["source_dataset_url"],
                      "license":source["license"], "artist":"RTSD creators; see source_info.json"})
    return items, pending, problems


def preview(items, directory, count=50):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    shuffled = list(items)
    random.Random(42).shuffle(shuffled)
    selected = shuffled[:count]
    for offset in range(0, len(selected), 9):
        batch = selected[offset:offset+9]
        fig, axes = plt.subplots(3,3,figsize=(18,13))
        for ax in axes.ravel():
            ax.axis("off")
        for ax,item in zip(axes.ravel(), batch):
            draw_boxes(ax,item["path"],item["rows"],item["annotation_name"])
        fig.tight_layout()
        fig.savefig(directory/f"labels_{offset//9+1:02d}.jpg",dpi=130,bbox_inches="tight")
        plt.close(fig)


def check(root=ROOT, previews=True):
    items, pending, problems = collect(root)
    counts = Counter(NAMES[int(row[0])] for item in items for row in item["rows"])
    humans = sum(x["annotation_origin"] != "existing" for x in items)
    negatives = sum(not len(x["rows"]) for x in items)
    report = {"completed_human_images":humans,"pending_manual_images":len(pending),"total_completed_images":len(items),
              "negative_images":negatives,"negative_fraction":negatives/max(len(items),1),
              "object_counts":{name:counts[name] for name in NAMES},"pending":pending,"problems":problems,
              "note":"Это проверка до разделения. Итоговый аудит после build проверит test/val и утечки."}
    write_json(root/"work"/"qc"/"annotation_check.json",report)
    if previews:
        preview(items,root/"work"/"qc"/"label_previews")
    print(json.dumps({k:v for k,v in report.items() if k != "pending"},ensure_ascii=False,indent=2))
    return items, pending, problems


def assign_groups(items, seed=42, trials=1000):
    groups = defaultdict(list)
    for item in items:
        groups[item["group_id"]].append(item)
    specifications = {}
    total_vector = np.zeros(5)
    for key, entries in groups.items():
        allowed = set.intersection(*(set(x["allowed_splits"]) for x in entries))
        forced = {x["fixed_split"] for x in entries if x.get("fixed_split")}
        if len(forced)>1 or (forced and not forced <= allowed):
            raise ValueError(f"Противоречивое разделение группы: {key}")
        vector = np.array([sum(int(row[0])==cls for x in entries for row in x["rows"]) for cls in range(4)]+[sum(not len(x["rows"]) for x in entries)],float)
        total_vector += vector
        specifications[key] = (len(entries),vector,forced or allowed)
    target_n = len(items)*.15
    target_v = total_vector*.15
    rng, best = random.Random(seed), None
    for _ in range(trials):
        order=list(groups);rng.shuffle(order)
        # Fixed source groups are assigned first.
        order.sort(key=lambda key:len(specifications[key][2]))
        counts={"val":0,"test":0};vectors={"val":np.zeros(5),"test":np.zeros(5)};assignment={}
        for key in order:
            number, vector, choices = specifications[key]
            scores=[]
            for split in sorted(choices):
                delta=0.0
                if split != "train":
                    delta=abs(counts[split]+number-target_n)-abs(counts[split]-target_n)
                    delta+=float(np.sum((np.abs(vectors[split]+vector-target_v)-np.abs(vectors[split]-target_v))/np.maximum(target_v,1)))
                scores.append((delta+rng.random()*.01,split))
            if not scores:raise ValueError(f"Нет разрешённой части для {key}")
            split=min(scores)[1];assignment[key]=split
            if split != "train":counts[split]+=number;vectors[split]+=vector
        score=sum(abs(counts[x]-target_n) for x in counts)
        score+=sum(10000 for split in counts for cls in range(4) if not vectors[split][cls])
        if best is None or score<best[0]:best=(score,assignment)
    if best[0]>=10000:
        raise ValueError("Нельзя покрыть четыре класса в val/test целыми группами. Добавь независимые съёмки редких классов.")
    result=[]
    for item in items:result.append({**item,"split":best[1][item["group_id"]]})
    for split in ["train","val","test"]:
        proportion=sum(x["split"]==split for x in result)/len(result)
        expected=.7 if split=="train" else .15
        if abs(proportion-expected)>.05:
            raise ValueError(f"Целые группы дали долю {split}={proportion:.1%}; нужно больше небольших независимых групп или явные fixed_split.")
    return result


def build(root=ROOT, output_name="dataset", allow_pending=False, baseline_all_reviewed=False):
    items,pending,problems=check(root,previews=False)
    if problems:raise ValueError("Исправь проблемы annotation_check.json")
    if pending and not allow_pending:raise ValueError("Остались неразмеченные кадры. Закончи их или внеси сознательно отклонённые имена в work/rejected.txt")
    if sum(x["annotation_origin"] != "existing" for x in items)<300:raise ValueError("Нужно минимум 300 самостоятельных разметок")
    if not 500<=len(items)<=800:raise ValueError("Итоговый объём должен быть 500–800")
    selected=assign_groups(items)
    output=(root/output_name).resolve()
    if not output.is_relative_to(root.resolve()):raise ValueError("Выход должен находиться внутри папки проекта")
    if output.exists() and any(output.iterdir()):raise ValueError("Выходная папка не пуста. Используй --out dataset_v2, старые данные не перезаписываются.")
    manifest=[]
    for row in selected:
        name=row["annotation_name"]
        original_name=name
        if Path(name).suffix.lower()=='.jfif':
            with Image.open(row['path']) as source:
                if source.format!='JPEG':raise ValueError('JFIF must contain JPEG bytes: '+name)
            name=Path(name).with_suffix('.jpg').name
        image=output/"images"/row["split"]/name
        label=output/"labels"/row["split"]/(Path(name).stem+".txt")
        image.parent.mkdir(parents=True,exist_ok=True);label.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(row["path"],image);shutil.copy2(row["label_path"],label)
        info={k:v for k,v in row.items() if k not in {"path","label_path","rows"}}
        info.update({"image":image.relative_to(output).as_posix(),"label":label.relative_to(output).as_posix()})
        info.update(annotation_sha256=file_hash(label),
                    review_status="source_existing_labels" if row["annotation_origin"]=="existing" else "human_review_completed")
        if name!=original_name:
            info.update(original_image_name=original_name,
                        filename_transform='JFIF extension renamed to JPG; JPEG bytes unchanged')
        manifest.append(info)
    output.mkdir(parents=True,exist_ok=True)
    (output/"data.yaml").write_text(yaml.safe_dump({"train":"images/train","val":"images/val","test":"images/test","names":dict(enumerate(NAMES))},sort_keys=False),encoding="utf-8")
    write_json(output/"manifest.json",{"classes":NAMES,"items":manifest})
    if (root/"work"/"duplicate_review.json").exists():
        shutil.copy2(root/"work"/"duplicate_review.json", output/"duplicate_review.json")
    audit = audit_dataset(output,root/"work"/"qc"/output.name,strict=True,
                          allow_balance_warnings=baseline_all_reviewed)
    readiness={"profile":"baseline_all_reviewed" if baseline_all_reviewed else "assignment_strict",
               "training_integrity_checks_passed":not audit["summary"]["issues"],
               "assignment_balance_issues":audit["summary"].get("assignment_balance_issues",[]),
               "source_distribution_note":"Train contains RTSD and Zenodo road captures; val contains independently grouped Commons photos. Interpret val as cross-source validation.",
               "all_reviewed_images_included":not allow_pending,
               "final_test_not_evaluated":True}
    write_json(output/"readiness.json",readiness)
    write_json(output/"stats.json",audit["summary"])
    archive_path=root/f"{output.name}.zip"
    with zipfile.ZipFile(archive_path,"w",compression=zipfile.ZIP_STORED) as archive:
        for path in sorted(output.rglob("*")):
            if path.is_file():archive.write(path,path.relative_to(output.parent).as_posix())
    print("ГОТОВО:",archive_path)


def extract(video, group, every=1.0, root=ROOT):
    import cv2
    if every <= 0:raise ValueError("Интервал --every должен быть положительным")
    if group not in load_json(root/"sources.json")["groups"]:raise ValueError("Сначала опиши group в sources.json")
    destination=root/"work"/"raw"/group
    destination.mkdir(parents=True,exist_ok=True)
    if any(destination.iterdir()):raise ValueError("Для нового видео используй отдельную пустую папку")
    capture=cv2.VideoCapture(str(video));fps=capture.get(cv2.CAP_PROP_FPS)
    if not capture.isOpened() or not fps:raise ValueError("Не открывается видео")
    step=max(1,round(fps*every));number=saved=0
    try:
        while True:
            ok,image=capture.read()
            if not ok:break
            if number%step==0:
                ok,payload=cv2.imencode(".jpg",image,[cv2.IMWRITE_JPEG_QUALITY,95])
                if not ok:raise ValueError("Ошибка кодирования кадра")
                payload.tofile(str(destination/f"frame_{number:07d}.jpg"));saved+=1
            number+=1
    finally:capture.release()
    print(f"Извлечено {saved} кадров. Это кандидаты; удали повторы и неподходящие сцены до register.")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest="command",required=True)
    commands.add_parser("register")
    commands.add_parser("check")
    command=commands.add_parser("import-yolo");command.add_argument("archive",type=Path);command.add_argument("--replace",action="store_true")
    command=commands.add_parser("build");command.add_argument("--out",default="dataset");command.add_argument("--allow-pending",action="store_true")
    command.add_argument("--baseline-all-reviewed",action="store_true",help="Keep all reviewed images; only class/negative balance deviations become warnings, never integrity errors")
    command=commands.add_parser("extract");command.add_argument("video",type=Path);command.add_argument("--group",required=True);command.add_argument("--every",type=float,default=1.0)
    args=parser.parse_args()
    if args.command=="register":register()
    elif args.command=="check":check()
    elif args.command=="import-yolo":import_yolo(args.archive,replace=args.replace)
    elif args.command=="build":build(output_name=args.out,allow_pending=args.allow_pending,baseline_all_reviewed=args.baseline_all_reviewed)
    elif args.command=="extract":extract(args.video,args.group,args.every)


if __name__=="__main__":
    try:main()
    except (ValueError,FileNotFoundError) as error:raise SystemExit(str(error))
