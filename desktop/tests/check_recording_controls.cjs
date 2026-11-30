/* Run against an idle local desktop server, with the URL as the first argument. */
const {spawn} = require('node:child_process');
const {mkdtemp, readFile, rm} = require('node:fs/promises');
const path = require('node:path');
const os = require('node:os');
const assert = require('node:assert/strict');
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
const url = process.argv[2];

async function until(fn) {
  for (let i = 0; i < 120; i++) {
    const value = await fn();
    if (value) return value;
    await sleep(100);
  }
  throw Error('Timed out: '+fn.toString());
}

async function main(){
  const state = () => fetch(url+'/api/live/state').then(r=>r.json());
  assert.equal((await state()).active,false,'Start with an idle microphone');
  const profile = await mkdtemp(path.join(os.tmpdir(),'melodymap-ui-'));
  const browser = spawn('C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
    ['--headless','--disable-gpu','--no-first-run','--remote-debugging-port=0','--user-data-dir='+profile,url],
    {windowsHide:true,stdio:'ignore'});
  let socket;
  try{
    const port = await until(async()=>{try{return (await readFile(path.join(profile,'DevToolsActivePort'),'utf8')).split('\n')[0]}catch{return false}});
    const tab = await until(async()=>(await (await fetch('http://127.0.0.1:'+port+'/json')).json()).find(t=>t.url.startsWith(url)));
    socket = new WebSocket(tab.webSocketDebuggerUrl);
    await new Promise((ok,fail)=>{socket.onopen=ok;socket.onerror=fail});
    let id=0;
    const pending=new Map();
    socket.onmessage=e=>{const m=JSON.parse(e.data);if(pending.has(m.id)){pending.get(m.id)(m);pending.delete(m.id)}};
    function command(method,params){
      return new Promise(ok=>{pending.set(++id,ok);socket.send(JSON.stringify({id,method,params}))});
    }
    async function js(expression){
      const m=await command('Runtime.evaluate',{expression,returnByValue:true});
      if(m.error || m.result.exceptionDetails) throw Error(JSON.stringify(m));
      return m.result.result.value;
    }
    await until(()=>js("document.readyState==='complete' && !!document.querySelector('#stopDock')"));
    assert(await js("liveDevice.value==='' && liveStop.getBoundingClientRect().width>0 && lampToggle.getBoundingClientRect().width>0"));
    await js("liveStart.click();liveStop.click()");
    await until(()=>js("document.querySelector('#liveStatus').textContent==='已停止' && !liveStart.disabled"));
    assert.equal((await state()).active,false);
    await js("liveStart.click()");
    const mic=await until(async()=>{const s=await state();return s.receiving_audio && s.device});
    await js("window.scrollTo(0,0)");
    await until(()=>js("!stopDock.hidden && !stopDock.disabled"));
    await js("stopDock.click()");
    await until(async()=>!(await state()).active);
    await until(()=>js("!liveStart.disabled"));
    await js("liveStart.click()");
    await until(async()=>(await state()).receiving_audio);
    await command('Input.dispatchKeyEvent',{type:'keyDown',key:'Escape',code:'Escape',windowsVirtualKeyCode:27});
    await until(async()=>!(await state()).active);
    console.log('Passed immediate stop, floating stop, Escape and repeat recording on',mic.name);
    await command('Browser.close',{}).catch(()=>{});
  }finally{
    socket?.close();
    await fetch(url+'/api/live/stop',{method:'POST'});
    if(browser.exitCode===null)browser.kill();
    await sleep(500);
    await rm(profile,{recursive:true,force:true,maxRetries:4,retryDelay:200});
  }
}
main().catch(e=>{console.error(e);process.exitCode=1});
