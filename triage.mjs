// The service never accepts a client disposition. The symbol cannot originate in a JSON body.
import {spawn} from 'node:child_process'
import path from 'node:path'
import fs from 'node:fs'
import {fileURLToPath} from 'node:url'
import {points,requireOK as check} from './web/domain.mjs'
import {hash,grant} from './projects.mjs'
const root=path.join(path.dirname(fileURLToPath(import.meta.url)),'vision')
const fallback=()=>({state:'pending',code:'unavailable',reason:'本机识别暂时不可用，请主管核对版面与位置。',engine:'未运行'})
let active=0
const waiting=[]
async function judge(data){
 check(waiting.length<5,'本机正在核对多张照片。请稍后重试。',429)
 if(active>=2)await new Promise(done=>waiting.push(done))
 active++
 try{
  if(!fs.existsSync(path.join(root,'vision_model_quantized.onnx')))return fallback()
  return await new Promise(resolve=>{
   const proc=spawn(path.join(root,'python.exe'),['-I','-B',path.join(root,'inspect28.py')],{
    cwd:root,windowsHide:true,stdio:['pipe','pipe','ignore'],timeout:20000,
    env:{SystemRoot:process.env.SystemRoot,WINDIR:process.env.WINDIR,PATH:root+';'+process.env.SystemRoot+'\\System32',PYTHONNOUSERSITE:'1'}
   })
   let out=''
   proc.stdout.on('data',b=>{if(out.length<4000)out+=b.toString('ascii')})
   proc.on('error',()=>resolve(fallback()))
   proc.stdin.on('error',()=>{})
   proc.on('close',status=>{
    try{
     const r=JSON.parse(out)
     if(!status&&r.invalid)return resolve({invalid:true})
     if(status||!['auto','fix','pending'].includes(r.state)||typeof r.reason!=='string'||typeof r.code!=='string')throw Error()
     resolve({...r,engine:['blur','small','light','no_ref','unsupported'].includes(r.code)?'本机预检':'CLIP + OpenCV'})
    }catch{resolve(fallback())}
   })
   proc.stdin.end(JSON.stringify(data))
  })
 }catch{return fallback()}
 finally{active--;waiting.shift()?.()}
}

export function assessor(db,svc){
 const cache=new Map()
 function prepare(u,b){
  grant(u,'shoot')
  const p=svc.run(u,{op:'get',id:b.id})
  const target=points(p).find(x=>x.id===b.key)
  check(target&&p.quote&&(!target.r.print||p.output[target.item]),'点位未放行，请先核对版本。',409)
  const r=target.r,current=p.site[b.key],ref=p.refs[r.id]
  check(!current||current.state==='fix','该点已有记录，请刷新。',409)
  check(b.stamp===p.stamps[b.key],'点位或版面已更新，请刷新后重拍。',409)
  check(typeof b.img==='string'&&b.img.startsWith('data:image/jpeg;base64,'),'请使用现场 JPEG 照片')
  const bytes=Buffer.from(b.img.slice(23),'base64')
  check(bytes.length>=200&&bytes.length<=3800000&&bytes[0]===255&&bytes[1]===216&&bytes.at(-1)===217,'图片无效或过大')
  const exists=db.prepare('SELECT 1 FROM images WHERE pid=? AND digest=?').get(p.id,hash(bytes))
  const id=hash(JSON.stringify([u.login,p.id,p.rev,b.key,b.stamp,hash(bytes)]))
  const repeated=ref&&db.prepare('SELECT count(*) AS n FROM images WHERE pid=? AND digest=(SELECT digest FROM images WHERE id=? AND pid=?)').get(p.id,ref,p.id).n>1
  return {id,exists:!!exists,ref,project:p.id,single:r.qty===1&&!repeated,panel:/牌|标识|指示|导视|展板|背板|看板|海报|画板|灯箱|易拉宝|展架|立牌|背景板|广告板|展示板|指引/.test(r.name)&&!/吊顶|顶面|天花|地贴|地面|地板|吊牌|地毯/.test(r.name)}
 }
 return async function assess(u,b,session){
  const a=prepare(u,b)
  const tag=hash(session+'|'+a.id)
  const now=Date.now()
  for(const [k,v] of cache)if(now-v.ts>90000)cache.delete(k)
  let report=cache.get(tag)?.report
  if(!report){
   if(a.exists)report={state:'fix',code:'duplicate',engine:'项目查重',reason:'本项目已使用这张图片。请重新拍摄当前点位和现场环境。'}
   else report=await judge({photo:b.img.slice(23),ref:a.ref?Buffer.from(svc.photo(u,a.project,a.ref)).toString('base64'):null,single:a.single,panel:a.panel})
  }
  check(!report.invalid,'无法读取图片。请重新拍摄或换一张清晰照片。')
  check(a.id===prepare(u,b).id,'核对时项目已更新，请刷新重试。',409)
  if(b.op==='assess'&&report.code!=='unavailable'){
   if(cache.size>128)cache.delete(cache.keys().next().value)
   cache.set(tag,{ts:now,report})
  }else cache.delete(tag)
  return report
 }
}
