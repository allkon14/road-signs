"""Checkpoint backups and validation galleries added for this HW2 project.

No training or network access on import. Browser downloads are best-effort;
the displayed links and Kaggle saved output are the fallback.
"""
from pathlib import Path, PurePosixPath
import hashlib
import json
import os
import shutil
import zipfile
import html
from urllib.parse import quote
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cv_pipeline as cv


def atomic_copy(source, target):
    source, target = Path(source), Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + '.partial')
    shutil.copy2(source, temporary)
    if cv.file_hash(source) != cv.file_hash(temporary):
        raise IOError('Copy checksum mismatch: ' + str(source))
    temporary.replace(target)
    return target


def checkpoint_files(work):
    return sorted(p for p in Path(work).glob('runs/*/weights/*.pt')
                  if p.name in {'best.pt', 'last.pt'} and p.stat().st_size)


def snapshot(work, output):
    """Atomic cumulative backup; never replace a useful backup with an empty one."""
    work, output = Path(work).resolve(), Path(output).resolve()
    if output.is_relative_to(work):
        raise ValueError('Backup archive must be outside WORK')
    weights = checkpoint_files(work)
    if not weights:
        raise ValueError('Нет обученных best.pt/last.pt: архив с одними ячейками не считается резервной копией.')
    files = sorted(p for p in work.rglob('*') if p.is_file()
                   and p.name not in {'backup_manifest.json', '_restored_from.json'}
                   and not p.name.endswith('.tmp') and not p.name.endswith('.partial'))
    manifest = {'format': 2, 'work_name': work.name,
                'checkpoints': {p.relative_to(work).as_posix(): cv.file_hash(p) for p in weights},
                'files': len(files), 'checkpoint_count': len(weights)}
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + '.partial')
    try:
        with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_STORED) as archive:
            for path in files:
                archive.write(path, path.relative_to(work).as_posix())
            archive.writestr('backup_manifest.json', json.dumps(manifest, indent=2))
        with zipfile.ZipFile(temporary) as archive:
            # Reading checkpoint bytes also checks their CRC before publication.
            for relative, expected in manifest['checkpoints'].items():
                if hashlib.sha256(archive.read(relative)).hexdigest() != expected:
                    raise IOError('Invalid checkpoint in backup: ' + relative)
        temporary.replace(output)
    except Exception:
        if temporary.exists():temporary.unlink()
        raise
    return output


def download_link(path, auto=False):
    """Show a regular file link, then optionally request a browser download."""
    from IPython.display import display, HTML, Javascript
    path = Path(path).resolve()
    # Notebook file links must be relative to its working directory, not the
    # website root /kaggle/working (which can become a Kaggle website 404 URL).
    url = quote(Path(os.path.relpath(path, Path.cwd())).as_posix(), safe='/')
    display(HTML(f'<p><a href="{html.escape(url, quote=True)}" download="{html.escape(path.name, quote=True)}">'
                 f'Скачать {html.escape(path.name)} ({path.stat().st_size / 1024**2:.1f} МБ)</a></p>'))
    print('Если ссылка не открылась, скачай этот файл через Output:',path)
    if auto:
        display(Javascript('''(() => {
const a = document.createElement('a');
a.href = %s; a.download = %s;
document.body.appendChild(a); a.click(); a.remove();
})()''' % (json.dumps(url), json.dumps(path.name))))


class BackupManager:
    def __init__(self, work, directory, every=10, auto_download=True, enabled=True):
        self.work, self.directory = Path(work), Path(directory)
        self.every, self.auto_download, self.enabled = int(every), bool(auto_download), bool(enabled)
        if self.every < 1:raise ValueError('CHECKPOINT_EVERY_EPOCHS must be >= 1')
        self.archive = self.directory / 'HW2_resume_latest.zip'

    def publish(self, run_id=None, notify=True):
        if not self.enabled:return None
        best = self.work/'runs'/str(run_id)/'weights/best.pt' if run_id else None
        exported = None
        if best and best.is_file():
            if Path(run_id).name != run_id:raise ValueError('Invalid run_id')
            exported = atomic_copy(best, self.directory/(run_id+'_best.pt'))
        archive = snapshot(self.work, self.archive)
        print(f'Резервная копия: {archive.name}; {archive.stat().st_size / 1024**2:.1f} МБ; '
              f'checkpoint-файлов: {len(checkpoint_files(self.work))}')
        if notify:
            if exported:download_link(exported, auto=self.auto_download)
            download_link(archive, auto=self.auto_download)
        return archive

    def progress(self, run_id, trainer):
        if not self.enabled:return
        if trainer is None:
            # Capture finished training BEFORE the extra validation/visualization.
            return self.publish(run_id, notify=False)
        epoch = int(trainer.epoch)+1
        if epoch == 1 or epoch % self.every == 0:
            print(f'Контрольная точка {run_id}, эпоха {epoch}')
            return self.publish(run_id, notify=True)


def restore(archive_path, work):
    """Restore cumulative archives; understand both flat and whole-session layouts."""
    archive_path, work = Path(archive_path), Path(work).resolve()
    digest = cv.file_hash(archive_path)
    receipt = work/'_restored_from.json'
    if receipt.exists() and json.loads(receipt.read_text(encoding='utf-8'))['sha256'] == digest:
        print('Этот архив уже восстановлен; новые результаты не перезаписываются.')
        return work
    if work.exists() and any(work.iterdir()):
        raise ValueError('WORK уже содержит результаты. Для продолжения оставь PREVIOUS_RESULTS_ZIP=None; восстановление не перезаписывает прогресс.')
    with zipfile.ZipFile(archive_path) as archive:
        names = archive.namelist()
        checkpoints = [n for n in names if PurePosixPath(n).name in {'best.pt','last.pt'}
                       and '/weights/' in n and archive.getinfo(n).file_size]
        if not checkpoints:
            raise ValueError('В архиве нет обученных весов. Файл .ipynb и картинки не заменяют best.pt/last.pt.')
        if not any(n.endswith('/run_record.json') for n in names):
            raise ValueError('В архиве нет run_record.json основного обучения. Архив предразметчика здесь не подходит.')
        prefixes = {n.split('runs/',1)[0] for n in checkpoints if 'runs/' in n}
        if len(prefixes) != 1:raise ValueError('Неоднозначная структура архива результатов')
        prefix = prefixes.pop()
        planned=[]
        for item in archive.infolist():
            if item.is_dir() or not item.filename.startswith(prefix):continue
            relative=item.filename[len(prefix):]
            target=(work/relative).resolve()
            if not target.is_relative_to(work):raise ValueError('Unsafe ZIP path')
            if relative == '_restored_from.json':continue
            planned.append((item,target))
        manifest_name=prefix+'backup_manifest.json'
        manifest=json.loads(archive.read(manifest_name)) if manifest_name in names else {}
        # Verify BEFORE extraction, so a failed archive cannot poison WORK.
        for relative,expected in manifest.get('checkpoints',{}).items():
            if hashlib.sha256(archive.read(prefix+relative)).hexdigest()!=expected:
                raise ValueError('Повреждены веса в архиве: '+relative)
        for name in names:
            if name.startswith(prefix) and name.endswith('/run_record.json'):
                record=json.loads(archive.read(name))
                if record.get('status') in {'trained','complete'}:
                    relative=PurePosixPath(name[len(prefix):]).parent/'weights/best.pt'
                    if Path(record['best_weights']).resolve()!=(work/str(relative)).resolve():
                        raise ValueError('WORK отличается от сохранённого пути весов. Используй прежний WORK: '+record['best_weights'])
                    if hashlib.sha256(archive.read(prefix+str(relative))).hexdigest()!=record['best_weights_sha256']:
                        raise ValueError('Веса не совпадают с run_record: '+name)
        if archive.testzip() is not None:raise ValueError('Повреждён ZIP результатов')
        work.mkdir(parents=True,exist_ok=True)
        for item,target in planned:
            target.parent.mkdir(parents=True,exist_ok=True)
            with archive.open(item) as source, target.open('wb') as destination:shutil.copyfileobj(source,destination)
    # Stable WORK is required by saved absolute checkpoint/evaluation paths.
    for path in work.glob('runs/*/run_record.json'):
        record=json.loads(path.read_text(encoding='utf-8'))
        if record.get('status')=='complete':
            best=Path(record['best_weights'])
            if not best.is_file() or cv.file_hash(best)!=record['best_weights_sha256']:
                raise ValueError('Восстановленные веса не совпадают с run_record: '+str(path))
    cv.write_json(receipt,{'sha256':digest,'archive_name':archive_path.name})
    print('Восстановлено checkpoint-файлов:',len(checkpoint_files(work)))
    return work


def gallery_table(audit, record):
    """Score VAL at the validation-selected operating threshold, with class-aware IoU=.5."""
    directory=Path(record['validation']['directory'])/'labels'
    threshold=record['validation']['operating_confidence']
    rows=[]
    for image in audit['images'].query("split == 'val'").to_dict('records'):
        gt=image['rows'];pred=cv.read_yolo(directory/(image['stem']+'.txt'),prediction=True)
        pred=pred[pred[:,5]>=threshold]
        overlaps=cv.iou_matrix(cv.xywh_to_xyxy(gt[:,1:5]),cv.xywh_to_xyxy(pred[:,1:5]))
        pairs=cv.greedy_pairs(overlaps,.5,gt[:,0,None]==pred[None,:,0])
        tp=len(pairs);fp=len(pred)-tp;fn=len(gt)-tp
        denom=2*tp+fp+fn
        rows.append({'stem':image['stem'],'image':image['image'],'TP':tp,'FP':fp,'FN':fn,
                     'F1':2*tp/denom if denom else 1.0,
                     'mean_matched_IoU':float(np.mean([overlaps[a,b] for a,b in pairs])) if pairs else 0.,
                     'correct_negative':len(gt)==0 and len(pred)==0,'errors':fp+fn})
    return pd.DataFrame(rows)


def validation_gallery(audit, record, out, number=3, show=True):
    """Best positive detections and worst mistakes, using already saved val predictions."""
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    table=gallery_table(audit,record)
    table.to_csv(out/'per_image_val_quality.csv',index=False)
    # Correct empty backgrounds must not crowd out informative best detections.
    informative=table[~table.correct_negative]
    best=informative[informative.TP>0].sort_values(['F1','mean_matched_IoU','TP'],ascending=[False,False,False]).head(number)
    worst=informative.sort_values(['F1','errors','mean_matched_IoU'],ascending=[True,False,True]).head(number)
    mapping={x['stem']:x for x in audit['images'].query("split == 'val'").to_dict('records')}
    pred_dir=Path(record['validation']['directory'])/'labels'
    paths=[]
    for tag,part in [('best',best),('worst',worst)]:
        if part.empty:
            print(f'{tag}: пока нет подходящих val-примеров при выбранном confidence.')
            continue
        fig,axes=plt.subplots(len(part),2,figsize=(15,4.5*len(part)),squeeze=False)
        for i,row in enumerate(part.to_dict('records')):
            image=mapping[row['stem']];pred=cv.read_yolo(pred_dir/(row['stem']+'.txt'),prediction=True)
            pred=pred[pred[:,5]>=record['validation']['operating_confidence']]
            cv.draw_boxes(axes[i,0],image['image'],image['rows'],f"Разметка — {row['stem']}")
            cv.draw_boxes(axes[i,1],image['image'],pred,
                          f"Предсказания: F1={row['F1']:.2f}; TP={row['TP']}, FP={row['FP']}, FN={row['FN']}",confidence=pred[:,5])
        fig.suptitle(record['run_id']+' — '+('Лучшие' if tag=='best' else 'Худшие')+' примеры на val',fontsize=14)
        fig.tight_layout();path=out/(tag+'_val.png');fig.savefig(path,dpi=130,bbox_inches='tight');paths.append(path)
        if show:plt.show()
        plt.close(fig)
    cv.write_json(out/'gallery_info.json',{'weights_sha256':record['best_weights_sha256'],
                  'dataset_fingerprint':record['dataset_fingerprint'],'split':'val',
                  'operating_confidence':record['validation']['operating_confidence'],
                  'ranking':'class-aware F1 at IoU=.5; ties by matched IoU; correct negatives excluded from best'})
    return table,paths
