"""Loopback-only UI; model/simulator live exclusively in subprocess workers."""
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
import json
from pathlib import Path
import subprocess
import sys
import threading
from urllib.parse import urlsplit,unquote
from .runner import new_run,save_json,ROOT

HTML='''<!doctype html><meta charset="utf-8"><title>vison-arm validation</title>
<style>body{font:16px system-ui;max-width:1100px;margin:24px auto;background:#151b25;color:#eee}select,input,button,textarea{font:inherit;margin:5px;padding:6px}img{width:100%}video{width:100%}pre{white-space:pre-wrap;max-height:350px;overflow:auto}table{border-collapse:collapse;width:100%;font-size:13px}td,th{border:1px solid #456;padding:6px}a{color:#8cf}</style>
<h1>模型闭环验证</h1><p>同步仿真：推理期间物理暂停；视频为模拟时间。单任务执行，取消不是抓取失败。</p>
<fieldset><legend>环境</legend><select id="environment"><option value="tabletop">桌面</option><option value="suspended_target_grasp">三维悬浮目标</option></select>
<p>同步三维悬浮目标测试，未模拟推理延迟期间的目标运动。独立单目标，无桌面支撑；仅支持 box/cylinder，选择该环境时使用独立场景。</p>
<label>资产<select id="spatial-asset"><option>box</option><option>cylinder</option></select></label>
<label>运动<select id="spatial-motion"><option>hover</option><option>linear_pingpong_3d</option><option>ellipse_3d</option></select></label>
<label>基座 XYZ m<input id="spatial-origin" value="0.55,-0.08,0.32"></label>
<label>方向 XYZ<input id="spatial-direction" value="1,0,1"></label>
<label>半范围 m<input id="spatial-range" type="number" value="0.03" step="0.005"></label>
<label>平面法向<input id="spatial-normal" value="0,1,0"></label>
<label>椭圆半径 m<input id="spatial-radii" value="0.03,0.02"></label>
<label>速度 cm/s<input id="spatial-speed" type="number" value="1" min="0" max="5" step="0.1"></label>
<label>加速度 m/s²<input id="spatial-accel" type="number" value="0.05" step="0.01"></label>
<label>启动延迟 s<input id="spatial-delay" type="number" value="1" step="0.1"></label>
<label>辅助<select id="spatial-assistance"><option value="off">完全撤去（默认验收）</option><option value="teaching">教学保留重力（独立评测）</option></select></label>
<label>淡出 s<input id="spatial-fade" type="number" value="0.05" step="0.05"></label>
<label>释放<select id="spatial-release"><option>fall</option><option>resume_hover</option></select></label>
</fieldset><label>场景<select id="scene"></select></label><label>初态<input id="initial" type="number" min="0"></label><label>场景种子<input id="seed" type="number" value="42"></label>
<label>目标<select id="target"></select></label><label>模型<select id="model"></select></label>
<p>注册模型：编辑 catalog.json 的 models；适配器名称必须已注册。下方可修改 checkpoint 与推理参数。</p>
<p id="model-contract"></p><textarea id="parameters" rows="5" cols="100"></textarea><br>
<label>噪声种子<input id="noise" type="number" value="100000" min="0"></label><label>执行前<input id="execute" type="number" value="5" min="1">步</label><label>最大步数<input id="horizon" type="number" value="400" min="31"></label>
<label>空 mask<select id="empty"><option value="continue">继续推理（复现）</option><option value="terminate">终止 target_lost</option></select></label>
<fieldset><legend>同步动态目标测试，未模拟推理延迟期间的目标运动</legend>
<p>支持注册桌面场景的圆柱、方块、黄油和奶油奶酪；按目标尺寸与实际初态检查路径。全局环路连续绕行，路径不安全时明确拒绝，不缩回局部往返。static 与 moving 使用相同平台。</p>
<label><input id="motion-enabled" type="checkbox">启用平台运动测试</label>
<label>类型<select id="motion-type"><option>global_loop</option><option>linear_pingpong</option><option>static</option></select></label>
<label>方向 X<input id="motion-x" type="number" value="1" step="0.1"></label><label>Y<input id="motion-y" type="number" value="0" step="0.1"></label>
<label>全局环路半径 m<input id="motion-radius" type="number" value="0.15" min="0.10" max="0.22" step="0.01"></label>
<label>局部往返半范围 m<input id="motion-range" type="number" value="0.03" min="0.001" max="0.06" step="0.001"></label>
<label>速度 cm/s<input id="motion-speed" type="number" list="speeds" value="1" min="0" max="5" step="0.1"></label><datalist id="speeds"><option value="1"><option value="3"><option value="5"></datalist>
<label>稳定后延迟 s<input id="motion-delay" type="number" value="1" min="0" max="60" step="0.1"></label>
<label>加速度 m/s²<input id="motion-accel" type="number" value="0.05" min="0.001" max="0.2" step="0.01"></label>
<p>方向为桌面世界 XY。全局环路直径为半径的两倍（20–44 cm），方向是环心的首选朝向；必要时自动选择其他安全朝向并记录。速度是巡航上限；低加速度时环路会限速。全局预览自动至少运行一圈（最多 120 s），可随时停止。</p>
<button onclick="start('motion-preview')">运动预览（不加载策略）</button></fieldset>
<button onclick="start('preview')">预览当前初态与目标 mask</button><button onclick="start('run')">开始验证</button><button onclick="stop()">停止/取消</button>
<p id="message"></p><img id="frame"><p>世界 XY 投影（XYZ 与姿态、状态、辅助权重、实际外力、验收见下方状态）：虚线参考路径，蓝色平台，橙色实际目标。离开腕部视野不等于停止运动。</p><canvas id="motion-map" width="600" height="400" style="max-width:100%;background:#202a36"></canvas><details open><summary>运行状态、动作、延迟与验收</summary><pre id="status"></pre></details><h2>批量对比</h2><div id="batches"></div><h2>历史记录</h2><div id="history"></div><video id="video" controls></video>
<script>
let catalog,active=null,trailRun=null,actualTrail=[];
const $=id=>document.getElementById(id);
function options(id,x){$(id).replaceChildren(...x.map(v=>{let o=document.createElement('option');o.value=v;o.textContent=v;return o}))}
function sceneChanged(){let s=catalog.scenes[$('scene').value];options('target',s.targets);$('initial').value=s.config.initial_state||0;$('initial').max=s.initial_state_count-1;$('seed').value=s.config.seed||0}
function modelChanged(){let name=$('model').value,model=catalog.models[name],contract=catalog.model_contracts?.[name];$('parameters').value=JSON.stringify(model,null,2);$('execute').value=Math.min(5,contract?.chunk_size||model.chunk_size||1);$('model-contract').textContent=contract?JSON.stringify(contract):'输入：'+JSON.stringify(catalog.model_inputs?.[name]||[])}
async function api(path,data){let r=await fetch(path,data?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)}:{});let j=await r.json();if(!r.ok)throw Error(j.error);return j}
async function start(mode){try{let scene={...catalog.scenes[$('scene').value].config,target:$('target').value,initial_state:+$('initial').value,seed:+$('seed').value,max_steps:+$('horizon').value};if($('motion-enabled').checked)scene.motion={enabled:true,type:$('motion-type').value,direction_xy:[+$('motion-x').value,+$('motion-y').value],half_range_m:+$('motion-range').value,loop_radius_m:+$('motion-radius').value,speed_mps:+$('motion-speed').value/100,start_delay_s:+$('motion-delay').value,acceleration_mps2:+$('motion-accel').value,seed:+$('seed').value};else delete scene.motion;if($('environment').value==='suspended_target_grasp'){
 const vector=id=>$(id).value.split(',').map(Number);
 scene={...scene,format_version:'1.2.0',suite:'custom_cube',task_id:0,task_name:'cube_tabletop',target:'cube_1',initial_state:0};delete scene.motion;
 scene.suspension={enabled:true,environment_type:'suspended_target_grasp',target_asset:$('spatial-asset').value,motion_type:$('spatial-motion').value,origin_position:vector('spatial-origin'),direction_xyz:vector('spatial-direction'),half_range_m:+$('spatial-range').value,plane_normal:vector('spatial-normal'),ellipse_radii_m:vector('spatial-radii'),speed_mps:+$('spatial-speed').value/100,acceleration_mps2:+$('spatial-accel').value,start_delay_s:+$('spatial-delay').value,gravity_assistance:$('spatial-assistance').value==='teaching',fade_s:+$('spatial-fade').value,release_behavior:$('spatial-release').value,seed:+$('seed').value};
 }else delete scene.suspension;if(mode==='motion-preview')scene.max_steps=Math.max(scene.max_steps,2420);let config={backend:catalog.backend||'grasp',scene,model:JSON.parse($('parameters').value),execute_steps:+$('execute').value,max_steps:scene.max_steps,control_hz:scene.control_hz,empty_mask_policy:$('empty').value,noise_seed:+$('noise').value,warmup_queries:1,inputs:catalog.model_inputs?.[$('model').value]||['wrist_rgb','target_mask','joint_pos','gripper_qpos','instruction']};let r=await api('/api/start',{mode,config});active=r.run_id;$('frame').removeAttribute('src');$('video').removeAttribute('src');$('status').textContent='正在初始化所选目标…';$('message').textContent='已启动 '+active}catch(e){$('message').textContent=e.message}}
async function stop(){try{await api('/api/stop',{});$('message').textContent='取消请求已发送；等待当前加载/推理结束后保存。'}catch(e){$('message').textContent=e.message}}
function drawMotion(s){
 const canvas=$('motion-map'),ctx=canvas.getContext('2d');ctx.clearRect(0,0,600,400);
 const path=s.motion_path,m=s.motion_state;if(!path||!m){ctx.fillStyle='white';ctx.fillText('等待运动路径与状态…',20,30);return}
 if(trailRun!==active){actualTrail=[];trailRun=active}if(!actualTrail.length||JSON.stringify(actualTrail.at(-1))!==JSON.stringify(m.target_position))actualTrail.push(m.target_position);if(actualTrail.length>3000)actualTrail.shift();
 const area=path.working_area_xy,low=area[0],high=area[1];
 const scale=Math.min(520/(high[0]-low[0]),320/(high[1]-low[1]));
 const point=p=>[40+(p[0]-low[0])*scale,360-(p[1]-low[1])*scale];
 const bounds0=point(low),bounds1=point(high);ctx.strokeStyle='#72859b';ctx.strokeRect(bounds0[0],bounds1[1],bounds1[0]-bounds0[0],bounds0[1]-bounds1[1]);
 ctx.strokeStyle='#b6c4d8';ctx.setLineDash([6,5]);ctx.beginPath();
 if(path.reference_samples){for(let [i,p] of path.reference_samples.entries()){let xy=point(p);if(i===0)ctx.moveTo(...xy);else ctx.lineTo(...xy)}}
 else if(path.type==='global_loop'){let c=point(path.center);ctx.arc(c[0],c[1],path.resolved_config.loop_radius_m*scale,0,2*Math.PI)}
 else{let d=path.resolved_config.direction_xy,n=Math.hypot(...d),r=path.type==='static'?0:path.resolved_config.half_range_m;let a=point([path.center[0]-r*d[0]/n,path.center[1]-r*d[1]/n]),b=point([path.center[0]+r*d[0]/n,path.center[1]+r*d[1]/n]);ctx.moveTo(...a);ctx.lineTo(...b)}ctx.stroke();ctx.setLineDash([]);
 ctx.strokeStyle='#ffae50';ctx.beginPath();for(let [i,p] of actualTrail.entries()){let xy=point(p);if(i===0)ctx.moveTo(...xy);else ctx.lineTo(...xy)}ctx.stroke();
 for(let [pos,color,r] of [[m.reference_position,'#eee',3],[m.platform_position,'#4cc7ff',7],[m.target_position,'#ffae50',4]]){let xy=point(pos);ctx.fillStyle=color;ctx.beginPath();ctx.arc(xy[0],xy[1],r,0,2*Math.PI);ctx.fill()}
 ctx.fillStyle='white';ctx.font='14px system-ui';ctx.fillText(path.type+' | '+m.phase+' | t='+m.sim_time.toFixed(2)+' s',20,20);
 ctx.fillText('实际目标 XYZ='+m.target_position.map(x=>x.toFixed(3)).join(',')+' | z='+m.target_position[2].toFixed(3)+' m | 参考峰值 '+(m.peak_speed_mps*100).toFixed(2)+' cm/s',20,390);
}
async function show(id){active=id;let s=await api('/runs/'+id+'/status.json');$('status').textContent=JSON.stringify(s,null,2);drawMotion(s);$('frame').src='/runs/'+id+'/last-frame.png?t='+Date.now();if(['completed','cancelled','error'].includes(s.status)){$('video').src='/runs/'+id+'/rollout.mp4'}}
async function poll(){try{let batches=await api('/api/batches');$('batches').replaceChildren(...batches.map(item=>{let box=document.createElement('div'),a=document.createElement('a'),table=document.createElement('table');a.href='/runs/'+item.id+'/summary.csv';a.textContent=item.id+' 汇总 CSV';let keys=['model','planned','finished','success_rate','reused','empty_mask_policy','denominator','success','wrong_target','target_lost','timeout','error','cancelled','latency_n','latency_p50','latency_p95'];for(let row of [Object.fromEntries(keys.map(k=>[k,k])),...item.summary]){let tr=document.createElement('tr');for(let k of keys){let td=document.createElement('td');td.textContent=String(row[k]??'');tr.append(td)}table.append(tr)}box.append(a,table);if(item.comparison_url){let compare=document.createElement('a');compare.href=item.comparison_url;compare.textContent='三模型进度 / 配对录像 / 原始记录';box.prepend(compare)}return box}));let h=await api('/api/history');$('history').replaceChildren(...h.map(x=>{let p=document.createElement('p'),b=document.createElement('button'),a=document.createElement('a');b.textContent=x.run_id+' | '+x.target+' | '+x.status+' | '+x.reason;b.onclick=()=>show(x.run_id);a.textContent='结果 / 文件';a.href='/runs/'+x.run_id+'/';p.append(b,a);return p}));if(active){let s=await api('/runs/'+active+'/status.json');$('status').textContent=JSON.stringify(s,null,2);drawMotion(s);$('frame').src='/runs/'+active+'/last-frame.png?t='+Date.now();if(['completed','cancelled'].includes(s.status)&&!$('video').src.endsWith('/'+active+'/rollout.mp4'))$('video').src='/runs/'+active+'/rollout.mp4'}}catch(e){$('message').textContent=e.message}}
(async()=>{catalog=await api('/api/catalog');options('scene',Object.keys(catalog.scenes));options('model',Object.keys(catalog.models));sceneChanged();modelChanged();$('scene').onchange=sceneChanged;$('model').onchange=modelChanged;await poll();setInterval(poll,2000)})();
</script>'''

def serve(root,catalog,port):
    root=Path(root).resolve();root.mkdir(parents=True,exist_ok=True)
    state={'process':None,'folder':None}; guard=threading.Lock()
    class Handler(SimpleHTTPRequestHandler):
        def __init__(self,*args,**kwargs): super().__init__(*args,directory=str(root),**kwargs)
        def reply(self,data,code=200):
            body=json.dumps(data).encode();self.send_response(code);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
        def do_GET(self):
            path=urlsplit(self.path).path
            if path=='/':
                body=HTML.encode();self.send_response(200);self.send_header('Content-Type','text/html; charset=utf-8');self.end_headers();self.wfile.write(body)
            elif path=='/api/catalog': self.reply(json.loads(Path(catalog).read_text()))
            elif path=='/api/batches':
                batches=[]
                for p in sorted(root.glob('*/summary.json'),reverse=True):
                    summary=json.loads(p.read_text())
                    if isinstance(summary,dict):
                        summary=[dict(model='ResNet '+str(n)+' steps',empty_mask_policy='continue',
                            denominator=r['planned'],**r.get('counts',{}),
                            latency_n=(r.get('latency_ms') or {}).get('n'),
                            latency_p50=(r.get('latency_ms') or {}).get('p50',0)/1000,
                            latency_p95=(r.get('latency_ms') or {}).get('p95',0)/1000)
                            for n,r in summary.items() if isinstance(r,dict) and 'planned' in r]
                    batches.append(dict(id=p.parent.name,summary=summary,comparison_url=('/runs/'+p.parent.name+'/compare.html') if (p.parent/'compare.html').is_file() else None))
                self.reply(batches)
            elif path=='/api/history':
                rows=[]
                for p in sorted(root.glob('*/status.json'),key=lambda p:p.stat().st_mtime,reverse=True):
                    try: rows.append(json.loads(p.read_text()))
                    except (OSError,ValueError): pass
                self.reply(rows)
            elif path.startswith('/runs/'):
                relative=unquote(path[len('/runs/'):]);candidate=(root/relative).resolve()
                if not candidate.is_relative_to(root): self.send_error(403);return
                self.path='/'+relative;super().do_GET()
            else:self.send_error(404)
        def do_POST(self):
            try:
                # Reject browser cross-origin writes; listen only on loopback.
                origin=self.headers.get('Origin')
                if origin and urlsplit(origin).netloc!=self.headers.get('Host'): raise ValueError('Cross-origin request rejected')
                n=int(self.headers.get('Content-Length','0'))
                if n>100000: raise ValueError('Request too large')
                data=json.loads(self.rfile.read(n) or b'{}')
                with guard:
                    busy=state['process'] is not None and state['process'].poll() is None
                    if self.path=='/api/stop':
                        if not busy: raise ValueError('No active task')
                        (state['folder']/'CANCEL').touch();self.reply({'status':'cancelling'});return
                    if self.path!='/api/start': self.send_error(404);return
                    if busy: self.reply({'error':'One task is already active'},409);return
                    if data['mode'] not in ('run','preview','motion-preview'): raise ValueError('Unknown mode')
                    from .runner import validate
                    validate(data['config']);folder=new_run(root);save_json(folder/'request.json',data['config'])
                    save_json(folder/'status.json',dict(run_id=folder.name,status='starting',target=data['config']['scene']['target'],reason=None))
                    with (folder/'worker.log').open('w') as log:
                        process=subprocess.Popen([sys.executable,str(ROOT/'scripts/validate_model.py'),data['mode'],str(folder/'request.json'),'--folder',str(folder)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
                    state.update(process=process,folder=folder)
                    def monitor():
                        code=process.wait()
                        p=folder/'result.json'
                        if not p.exists():
                            r=dict(run_id=folder.name,status='error',reason='error',error=f'Worker exited {code} before finalization; inspect worker.log',target=data['config']['scene']['target'])
                            save_json(p,r);save_json(folder/'status.json',r)
                    threading.Thread(target=monitor,daemon=True).start()
                    self.reply({'run_id':folder.name})
            except Exception as e:self.reply({'error':str(e)},400)
    print(f'Validation UI: http://127.0.0.1:{port}',flush=True)
    ThreadingHTTPServer(('127.0.0.1',port),Handler).serve_forever()
