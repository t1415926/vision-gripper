"""Document and verify the explicit 2026-11-01 output archival."""
import json
from collections import Counter
from pathlib import Path
import urllib.request

root = Path('/aidata/Dts/vison-arm')
out = root / 'outputs'
archive = root / 'outputs-archive/20261101-142705'
m = json.loads((archive / 'migration.json').read_text())
assert m['complete'] and all(x['status'] == 'verified' for x in m['moves'])
assert all(Path(x['destination']).exists() and not Path(x['source']).exists() for x in m['moves'])
index = out / 'campaign-train-4gpu-visible-v2-20261029/successful-trajectories.json'
records = json.loads(index.read_text())
missing = [x['result']['path'] for x in records if not Path(x['result']['path']).is_file()]
assert not missing, missing[:5]
cp = out / 'training-runs/wrist-smolvla-v1/checkpoints/step-00030000'
assert (cp / 'COMPLETE').is_file() and (cp / 'model.safetensors').is_file()
assert (out / 'training-prepared/wrist-v1/manifest.json').is_file()
runs = []
for p in sorted((out / 'validation').glob('*/config.json')):
    c = json.loads(p.read_text())
    result = json.loads((p.parent / 'result.json').read_text()) if (p.parent / 'result.json').exists() else {}
    runs.append(dict(run=p.parent.name, model=c.get('model'), result_status=result.get('status'), result_reason=result.get('reason')))
try:
    with urllib.request.urlopen('http://127.0.0.1:8765/', timeout=10) as r: health = r.status
except Exception as e: health = str(e)
def classify(name):
    if name.startswith('campaign-train-4gpu-visible'): return '正式训练数据'
    if name == 'training-prepared': return '训练索引与归一化准备结果'
    if name == 'training-runs': return '实际训练结果与 checkpoint'
    if name in ['inference-preview','latency','mask-experiments','validation']: return '实际模型推理与验证结果（含失败/取消证据）'
    if name.startswith(('environment-','visibility-')): return '数据采集场景与可见性资格记录'
    if name.startswith(('native-grasp-', 'native-assets-', 'native-gripper-')): return '专家/资产/抓取验证结果（部分被配置引用）'
    if name.startswith(('scene-options-', 'multiscene-', 'wrist-recording-')): return '历史样例数据及场景/录制验证结果'
    if name == 'native-expert-change-20261029': return '开发变更证据：被 record_native_expert_changes.py 直接引用，暂保留'
    return '管理索引'
items = [dict(name=p.name, category=classify(p.name)) for p in sorted(out.iterdir()) if p.name not in ['README.md','catalog.json']]
v = dict(date='2026-11-01', archive=str(archive), migrated_items=len(m['moves']), migrated_bytes=sum(x['before']['bytes'] for x in m['moves']), categories=dict(Counter(x['category'] for x in m['moves'])), skipped=m['skipped'], successful_hdf5_paths_checked=len(records), missing_hdf5_paths=missing, final_checkpoint_present=True, validation_http_status=health, retained=items, validation_runs=runs, scope='Checked path existence and migration inode/size/mtime signatures; did not revalidate all HDF5 contents or hash all tensor data.')
(archive / 'verification.json').write_text(json.dumps(v, ensure_ascii=False, indent=2))
(out / 'catalog.json').write_text(json.dumps(dict(date=v['date'], archive=str(archive), entries=items), ensure_ascii=False, indent=2))
lines = ['# outputs 分类索引', '', '整理日期：2026-11-01。正式数据和实验继续使用原路径，避免破坏 HDF5 索引、checkpoint 配置及运行中的服务。', '', '| 路径 | 类别 |', '|---|---|']
lines += [f"| `{x['name']}` | {x['category']} |" for x in items]
lines += ['', '## 已迁出', '', f"共 {v['migrated_items']} 项，约 {v['migrated_bytes']/1024**3:.2f} GiB，迁到 `{archive}`。", '', '- mock-policy：假策略集成测试。', '- training-smoke：2–3 步训练/恢复 smoke test，包含测试 checkpoint。', '- functional-tests：schema、mask、grasp、collector、inspection、preflight 与开发批次测试。', '- development-backups：源码、配置与部署前备份。', '- superseded-plans：全部仍为 pending、且没有 HDF5 的旧采集计划。', '- historical-records：历史删除说明，作为记录保存。', '', '迁移清单和校验：归档目录下 migration.json、verification.json。同文件系统重命名，没有删除文件，也不释放磁盘空间。历史文件中的绝对路径保持原样；查看旧测试时按清单定位，重跑前调整路径或恢复原位置，不覆盖新输出。', '', '## 后续约定', '', '- 正式采集、实际训练及实际模型验证继续写入本目录对应子目录。', '- 新功能测试使用项目根目录下 `test-outputs/<功能>/<run_id>/`；测试命令显式传 output/root，避免再混入正式输出。', '- 开发备份使用 `development-backups/<日期>/<任务>/`；历史测试归档使用 `outputs-archive/<日期>/`。', '- 实际模型抓错、超时、取消和错误日志是验证证据，不按失败结果删除。', '- 原生抓取与场景资格记录可能被 configs 引用，迁移前必须检查引用。', '- native-expert-change-20261029 仍被历史变更脚本直接读取，本次暂保留。', '', '## 本次检查', '', f"- 成功索引中的 {len(records)} 个 HDF5 路径全部存在；未重新逐文件检查内容。", '- 正式 step-00030000 模型与 COMPLETE 标记存在；训练准备 manifest 存在。', f'- 验证平台 HTTP 状态：{health}。', '- 迁移项目逐项验证目录条目、inode、大小及修改时间一致；不宣称对全部文件做内容哈希。', '']
(out / 'README.md').write_text('\n'.join(lines))
print(json.dumps({k:val for k,val in v.items() if k not in ['retained','validation_runs']}, ensure_ascii=False, indent=2))
print('VALIDATION RUNS', json.dumps(runs, ensure_ascii=False))
