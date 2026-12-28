const DISPATCH="https://api.github.com/repos/whoisnavneet/hinglishvoiceover/actions/workflows/techwestnews.yml/dispatches";
async function send(env,chat,text){
  const r=await fetch("https://api.telegram.org/bot"+env.TELEGRAM_BOT_TOKEN+"/sendMessage",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({chat_id:chat,text})});
  return r.ok;
}
async function dispatch(env,inputs={}){
  const r=await fetch(DISPATCH,{method:"POST",headers:{Authorization:"Bearer "+env.GITHUB_PAT,Accept:"application/vnd.github+json","Content-Type":"application/json","User-Agent":"TechWestNews-Telegram-Worker","X-GitHub-Api-Version":"2022-11-28"},body:JSON.stringify({ref:"main",inputs})});
  return {ok:r.ok,status:r.status};
}
export default {async fetch(request,env){
  if(request.method!=="POST")return new Response("OK");
  if(!env.WEBHOOK_SECRET || request.headers.get("X-Telegram-Bot-Api-Secret-Token")!==env.WEBHOOK_SECRET)return new Response("Unauthorized",{status:401});
  let update;try{update=await request.json()}catch{return new Response("Bad Request",{status:400})}
  const msg=update.message;
  if(!msg||typeof msg.text!=="string")return new Response("OK");
  const chat=String(msg.chat?.id??"");
  if(chat!==String(env.TELEGRAM_CHAT_ID))return new Response("OK");
  const sender=String(msg.from?.id??"");
  const allowed=env.TELEGRAM_APPROVER_USER_ID?String(env.TELEGRAM_APPROVER_USER_ID):(msg.chat?.type==="private"?chat:"");
  if(!allowed||sender!==allowed)return new Response("OK");
  const text=msg.text.trim(),cmd=text.split(/\s+/)[0].split("@")[0].toLowerCase();
  if(cmd==="/start"||cmd==="/help"){
    await send(env,chat,"TechWestNews commands: /run or /news resumes the unified daily production. Reply APPROVED or REJECTED directly to the delivered video.");
  }else if(cmd==="/run"||cmd==="/news"){
    const result=await dispatch(env);
    await send(env,chat,result.ok?"Unified production requested. It resumes from the saved checkpoint.":"Unable to start production (GitHub "+result.status+").");
  }else if(/^APPROVED$|^REJECTED(?:\s|$)/i.test(text)){
    const original=msg.reply_to_message;
    const m=original?.caption?.match(/^TechWestNews (\d{4}-\d{2}-\d{2}) — reply APPROVED to publish\.$/);
    if(!m||!original.video||!original.from?.is_bot){await send(env,chat,"Reply directly to the delivered TechWestNews video with APPROVED or REJECTED.");return new Response("OK")}
    const decision=/^APPROVED$/i.test(text)?"APPROVED":"REJECTED";
    const result=await dispatch(env,{edition:m[1],decision,message_id:String(original.message_id)});
    await send(env,chat,result.ok?(decision==="APPROVED"?"Approval submitted for receipt validation. Publication requires the authorized browser.":"Rejection submitted. Share revision feedback in the TechWestNews production chat; the rejected video will be preserved."):"Decision dispatch failed (GitHub "+result.status+").");
  }else if(cmd==="/topic"){
    await send(env,chat,"The unified workflow handles the verified five-story edition. Use /run to resume it.");
  }
  return new Response("OK");
}};
