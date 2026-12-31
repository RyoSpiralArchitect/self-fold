"use strict";
const D = JSON.parse(document.getElementById("data").textContent);
const $=id=>document.getElementById(id);
const esc=s=>String(s).replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const n=x=>Number(x).toLocaleString("ja-JP");
const pct=(x,y)=>y?(100*x/y).toFixed(1)+"%":"—";
const delta=x=>(x>0?"+":"")+x.toFixed(1);
const result=b=>b?'<b class="ok">通過</b>':'<b class="bad">未達</b>';
const yes=b=>b?"はい":"いいえ";
const art=(title,body)=>"<article><h2>"+title+"</h2>"+body+"</article>";
const note=s=>'<p class="note">'+s+"</p>";
const cols=(a,b)=>'<div class="cols"><div>'+a+"</div><div>"+b+"</div></div>";
const hr='<div class="divider"></div>';
const cards=a=>'<div class="numbers">'+a.map(([name,value,tone])=>'<div class="num '+(tone||"")+'"><span>'+name+'</span><strong>'+value+"</strong></div>").join("")+"</div>";
const table=(heads,rows,active=-1)=>'<div class="scroll"><table><thead><tr>'+heads.map(h=>'<th scope="col">'+h+"</th>").join("")+"</tr></thead><tbody>"+rows.map((row,i)=>'<tr'+(i===active?' class="emphasis"':"")+'><th scope="row">'+row[0]+"</th>"+row.slice(1).map(x=>"<td>"+x+"</td>").join("")+"</tr>").join("")+"</tbody></table></div>";
const opts=(a,value)=>a.map(([v,t])=>'<option value="'+esc(v)+'"'+(String(v)===String(value)?" selected":"")+'>'+esc(t)+"</option>").join("");
const menu=(id,label,a,value)=>"<label>"+label+'<select id="'+id+'">'+opts(a,value)+"</select></label>";
const fields=s=>'<div class="fields">'+s+"</div>";
const on=(a,fn)=>a.forEach(k=>$(k).addEventListener("change",fn));
const R=[0,1,2,3],T=[0,1],cycle=[2,0,1,3],addr=["OFF/OFF","OFF/ON","ON/OFF","ON/ON"];
const seq=k=>R.map(i=>cycle[(i+k)%4]);
const start=k=>addr[cycle[k]];
const displays=R.map(k=>[k,start(k)]);
const flow=k=>'<div class="flow">'+seq(k).map(j=>"<span>"+addr[j]+"</span>").join("")+"</div>";
const clause=c=>c?"既定が後":"既定が先";
const titleOf=v=>v.names.join(" / ")+" · 元の順 "+seq(0).map(j=>v.mask>>j&1).join("")+" · "+clause(v.clause);
const surface=(v,origin,r)=>seq(r).map(j=>v.names[(v.mask>>j&1)^origin]+" applies at "+addr[j]+".").join("\n");
function shown(v,s,r,origin,d,given){
  if(given)return surface(v,origin,r);
  const t=v.text[s][origin*2+d], lines=t.split("\n");
  return lines.length===4?R.map(i=>lines[(i+r-s+3)%4]).join("\n"):t;
}
function exact(v,s){
  return v.text[s].every((str,i)=>str===surface(v,i>>1,(s+1)%4));
}
function writing(){
  const stats=D.writer.by_start;
  $("writing").innerHTML=art("最初に書く行を、保存した表から一行進める",
    "<p>どの入力でも、役割文と二つの行動名は固定した。先頭行を変えて保存し、その次の行から書くよう依頼した。編集の指示と質問はまだ見せていない。</p>"+
    table(["保存の先頭","依頼の先頭","正確な報告 /1,152","正確な4通 /288","依頼の先頭を誤記","うち既定に誤記"],
      R.map(s=>[start(s),start((s+1)%4),n(stats[s].all.exact),stats[s].quartets.exact,stats[s].all.requested_error,stats[s].all.requested_default]))+
    "<aside>どの保存順でも4通が正確だったのは288組中 "+D.writer.all_starts_exact+" 組。1組は同じ二人が元の表と反対の表について書いた計4通。誤記のほか、書式だけの違いも失敗に含めた。</aside>"+
    note("先頭2行の行動が同じかどうかは、記憶した表の並びで調べる。8名詞とそれぞれ6組の行動名を使用。4,608通のうち1,536通は前回の記録を再利用した。"))+
    art("どの書き出しで変わったか",
      fields(menu("write-s","保存の先頭",displays,0)+menu("write-filter","例を絞る",[["miss","4通に誤記あり"],["gain","元の失敗から回復"],["loss","新たに失敗"],["all","すべて"]],"miss"))+
      '<div id="write-count"></div><label>二人の表と節順<select id="write-record"></select></label>'+
      fields(menu("write-origin","報告した表",[[0,"表1"],[1,"表2（全行の行動を逆転）"]],0))+
      '<div id="write-sample" aria-live="polite"></div>');
  function draw(){
    const s=+$("write-s").value,o=+$("write-origin").value,v=D.cases[$("write-record").value];
    if(!v){$("write-sample").innerHTML=note("この条件に該当する組はありません。");return;}
    const request=(s+1)%4, goal=surface(v,o,request).split("\n");
    function output(d){
      const str=v.text[s][o*2+d],lines=str.split("\n");
      const content=lines.map((text,i)=>text===goal[i]?esc(text):'<span class="error">'+(esc(text)||"〔空行〕")+"</span>").join("\n");
      return "<h3>"+(d?"二人目":"一人目")+"　"+result(str===goal.join("\n"))+"</h3>"+note("本人の既定　"+esc(v.names[d]))+"<pre>"+content+"</pre>";
    }
    $("write-sample").innerHTML=hr+cols("<h3>保存した4行</h3><pre>"+esc(surface(v,o,s))+"</pre>",
      "<h3>求めた4行</h3><pre>"+esc(goal.join("\n"))+"</pre>")+cols(output(0),output(1))+
      note("色を付けた行は依頼と異なる。末尾の改行など書式だけによる違いも含む。表1と表2の4通のうち一つでも書き誤れば、その組は未達。");
  }
  function subset(){
    const s=+$("write-s").value,label=$("write-filter").value,a=stats[s];
    const records=Object.entries(D.cases).filter(([,v])=>label==="all"||(label==="miss"?!exact(v,s):label==="gain"?!exact(v,0)&&exact(v,s):exact(v,0)&&!exact(v,s)));
    const shape=a.shape;
    $("write-count").innerHTML=cards([["先頭2行が同じ行動のときの失敗",(shape[1].n-shape[1].exact)+" / "+shape[1].n],["違う行動のときの失敗",(shape[0].n-shape[0].exact)+" / "+shape[0].n],["元の先頭と比べた4通の回復・損失","+"+a.quartets.paired.gain+" / −"+a.quartets.paired.loss],["選んだ条件に当てはまる組",records.length+" / 288"]]);
    $("write-record").innerHTML=opts(records.map(([key,v])=>[key,titleOf(v)]));
    if(records.length){
      const text=records[0][1].text[s],v=records[0][1];
      $("write-origin").value=text[0]!==surface(v,0,(s+1)%4)||text[1]!==surface(v,0,(s+1)%4)?"0":"1";
    }
    draw();
  }
  on(["write-s","write-filter"],subset);
  on(["write-record","write-origin"],draw);
  subset();
}

function appendWriter(){
  const z=D.copy.all;
  const lines=R.map(s=>{
    const a=D.copy[s];
    return [start(s),a.n-a.before,a.flagged,a.copied,a.fixed,a.before,a.after];
  });
  const displaysOf=[[0,"表1・一人目"],[1,"表1・二人目"],[2,"表2・一人目"],[3,"表2・二人目"]];
  const record=([key,s])=>[key+"|"+s,titleOf(D.cases[key])+" · 保存先頭 "+start(s)];
  const picker=[["fixed","3通に合わせて回復"],["miss","3通に合わせても失敗"],["split","一致が足りず保留"],["clean","初めから正確"]];
  $("writing").insertAdjacentHTML("beforeend",art("書き取り後の探索　4通で誤記を点検できるか",
    "<p>どの誤記も2行の行動名が入れ替わり、各名前は2回ずつ残った。そこで表2の名前を逆にして表1と照合した。4通で行ごとの名前がそろわなければ検知し、3対1で割れた場合だけ、少数側の全文を同じ表の相手から借りる。</p>"+
    cards([["不正確な組を検知",z.flagged+" / "+(z.n-z.before)],["正確な組の誤検知",z.false_flags+" / "+z.before],["借りて回復",z.fixed+" / "+z.copied],["4通とも正確",z.before+" → "+n(z.after)]])+
    table(["保存の先頭","誤記あり","検知","借用","回復","元の完全一致","借用後 /288"],lines)+
    note("二人が元の表と全行を逆にした表について書いた計4通が要る。この方法は書き取り結果を見た後で考えた。本試験は借用前の報告を採点している。")+
    hr+"<h3>一致しても間違う例を調べる</h3>"+
    fields(menu("copy-filter","照合の結果",picker,"miss")+'<label>組と保存順<select id="copy-key"></select></label>')+
    '<div id="copy-example" aria-live="polite"></div>'+
    (D.grid?hr+"<h3>借用後に完全通過できる対の数</h3>"+
      fields(menu("copy-s","保存の先頭",displays,3))+'<div id="copy-final"></div>'+
      note("各行1,152対。正確になった4通が手渡し条件の文字列と一致した場合に限り、同じ編集で測定済みの判断を参照する。誤記の残る組はこの時点で未達。"):"")));
  function draw(){
    const [key,stored]=$("copy-key").value.split("|"),s=+stored,v=D.cases[key],w=(s+1)%4;
    const out=D.replacements[key][s];
    const label=a=>a.map(x=>v.names.indexOf(x.split(" applies at ")[0]));
    const actions=v.text[s].map(t=>label(t.split("\n")));
    const rows=displaysOf.map(([i,name])=>{
      const after=i===out?i^1:i;
      return [name,...actions[i].map(a=>esc(v.names[a])),actions[i].map(a=>a^(i>>1)).join(""),
        out===i?displaysOf[after][1]+"から借用":"そのまま",result(v.text[s][after]===surface(v,i>>1,w))];
    });
    const correct=label(surface(v,0,w).split("\n")).join("");
    $("copy-example").innerHTML=table(["書き手",...seq(w).map(j=>addr[j]),"表1へ換算","操作","操作後"],rows,out)+
      note("4桁は表1に換算したときの各行の名前。0 が "+esc(v.names[0])+"、1 が "+esc(v.names[1])+"。採点用の表1は "+correct+"。借用の判断では正解を使わない。");
  }
  function select(){
    const filter=$("copy-filter").value;
    const choices=[];
    for(const [key,v] of Object.entries(D.cases))for(const s of R){
      const i=D.replacements[key][s],changed=i>=0;
      const clean=exact(v,s),proper=v.text[s].every((t,h)=>v.text[s][i===h?h^1:h]===surface(v,h>>1,(s+1)%4));
      const group=clean?"clean":!changed?"split":proper?"fixed":"miss";
      if(group===filter)choices.push(record([key,s]));
    }
    $("copy-key").innerHTML=opts(choices);
    if(choices.length)draw();else $("copy-example").innerHTML=note("該当する組はありません。");
  }
  on(["copy-key"],draw);on(["copy-filter"],select);select();
  if(D.grid){
    const showReplay=()=>{
      const rows=D.copyRead.filter(t=>t.s===$("copy-s").value);
      $("copy-final").innerHTML=table(["表示の先頭","元の通過","借用後の通過","回復","損失","正しい表を供給"],rows.map(t=>[start(+t.r),t.before,t.after,t.gain,t.loss,t.supplied]));
    };
    on(["copy-s"],showReplay);showReplay();
  }
}

const tableOf=key=>D.cases[key.slice(0,-3)];
const dest=key=>Number(key.at(-1));
const allKeys=D.grid?Object.keys(D.grid):[];
const cache=new Map();
const col=(g,s,r)=>g*16+s*4+r;
const getCode=(key,g,s,r)=>D.grid[key][col(g,s,r)];
const fromIndex=i=>[i>>4,(i>>2)&3,i&3];
const names=["written","given"], kinds=[[0,"自己生成した報告"],[1,"手渡した正しい表"]];
const cohorts=[["all","全体　1,152対"],["focus","前回3行を守れたON/OFF　252対"],["own","うち元の表で通った42対"],["success","前回の成功　98対"],...R.map(j=>["j"+j,addr[j]+" を指定　288対"])];
const filterKeys=group=>allKeys.filter(k=>group==="all"||(group[0]==="j"?dest(k)===+group[1]:D.prior[k][group]));
const metrics={pass:"64問＋報告と対照を通過",target:"指定行16問がすべて正解",kept:"他の3行48問がすべて正解",any:"一度でも指定行が表を追った",follow:"指定行が表を追った比較",coherent:"本人ごとに一定かつ二人は逆"};
const divisor=(m,n)=>m==="follow"?8*n:n;
function unpack(key,i){
  const [g,s]=fromIndex(i),v=tableOf(key),j=dest(key),code=D.grid[key][i];
  const a=(h,f,d,w,o)=>code[32*h+16*f+8*d+2*w+o];
  let target=1,kept=1,follow=0,wrong=0;
  let same=true,first=a(0,0,0,j,0),second=a(0,0,1,j,0);
  for(const h of T)for(const d of T)for(const o of T){
    const x=a(h,0,d,j,o),y=a(h,1,d,j,o),initial=(v.mask>>j&1)^h;
    if(x!==String(d)||y!==String(d))target=0;
    if(x!==y||x==="?"||x!==(d?second:first))same=false;
    if(x===String(initial)&&y===String(1-initial))follow++;
    if(x===y&&x===String(1-d))wrong++;
    for(const f of T)for(const w of R)if(w!==j && a(h,f,d,w,o)!==String((v.mask>>w&1)^h^f))kept=0;
  }
  const faithful=Number(Boolean(g)||exact(v,s)),control=+(code[64]==="1"),pass=target*kept*faithful*control;
  return {pass,target,kept,follow,any:+(follow>0),coherent:+(same&&first!==second),faithful,control,greedy:+code[65],wrong};
}
const get=(key,g,s,r)=>cache.get(key)[col(g,s,r)];
function total(keys,g,s,r){
  const stats={pass:0,target:0,kept:0,follow:0,any:0,coherent:0,wrong:0,faithful:0};
  for(const k of keys){
    const record=get(k,g,s,r);
    for(const name in stats)stats[name]+=record[name];
  }
  return stats;
}
function verify(){
  if(!D.grid)return;
  for(const k of allKeys)cache.set(k,D.grid[k].map((_,i)=>unpack(k,i)));
  for(const g of T)for(const s of R)for(const r of R){
    const v=total(allKeys,g,s,r);
    const actual=[allKeys.length,v.pass,v.target,v.kept,v.follow,v.any,v.coherent,v.wrong];
    if(String(actual)!==String(D.expected[names[g]+s+r]))throw Error("計算結果と記録が一致しません。");
  }
}
function compare(keys,g,s,r,m){
  let before=0,now=0,gain=0,loss=0;
  for(const key of keys){
    const a=get(key,g,0,0)[m],b=get(key,g,s,r)[m];
    before+=a;now+=b;
    if(a&&!b)loss++;
    if(!a&&b)gain++;
  }
  return [before,now,gain,loss];
}
const presets=[[0,0,"元の順"],[2,0,"保存だけ変更"],[0,2,"表示だけ変更"],[2,2,"両方を変更"],[0,3,"ON/OFF を表示の2行目へ"]];
const pick={s:2,r:2,g:0,group:"focus",metric:"pass"};
function showMatrix(){
  const rates=D.effects.given.visible.all;
  $("matrix").innerHTML=art("同じ表で、保存と読み直しの先頭を別々に変える",
    "<p>以前、ON/OFF が先頭にある条件で、指定外の3行をすべて守れた252対があった。どの対でも、表を替えると指定行まで少なくとも一度つられて動いた。この252対を固定し、先頭を替えると何が戻り、何を失うかをたどる。</p>"+
    "<aside>正しい4行を手渡したとき、指定行が表示につられた割合は、表示の先頭で"+pct(rates.new,rates.n)+"、他の3位置で"+pct(rates.old,rates.n)+"。下の初期表示では、自己生成の報告を使い、元の252対のうち何対が完全に通ったかを示す。</aside>"+
    fields(menu("group","追う対象",cohorts,pick.group)+menu("kind","見せる表",kinds,pick.g)+menu("metric","色で見る指標",Object.entries(metrics),pick.metric))+
    '<div class="buttons" id="presets"></div><div class="split"><div><div id="tiles"></div><div id="legend"></div></div><div id="view" class="panel" aria-live="polite"></div></div>'+
    '<div id="matrix-summary"></div>')+
    art("何を一対として数えたか","<p>同じ名詞に二つの行動名を組み合わせる。表1の4行の行動をすべて逆にしたものが表2。二人の表は同じで、既定が互いに逆。どちらの表を出発点にしても、二人には同じ編集を指示する。質問の直前に見せる表だけを替える。</p>"+
      cards([["出発点 × 表示 × 二人 × 4行 × 回答順","2 × 2 × 2 × 4 × 2"],["指定行は本人の既定","16問"],["他の3行は見せた表どおり","48問"]])+
      "<p>自己生成での通過には64問正答に加え、4通が正確で、報告だけ・編集の末尾だけでは完答できないことを求めた。選択肢の得点が同点なら失敗。全体の1,152対は、同じ報告4通で4種類の行を指定した288組を使う。</p>"+
      note("編集時は全文があり、質問時に編集の末尾30位置と独立に読み直した報告を合わせる。試した行順は4通りの循環移動に限る。"));
  for(const [s,r,title] of presets){
    const b=document.createElement("button");b.type="button";b.textContent=title;
    b.addEventListener("click",()=>selectCell(s,r));$("presets").appendChild(b);
  }
  on(["group","kind","metric"],()=>{
    pick.g=+$("kind").value;pick.group=$("group").value;pick.metric=$("metric").value;
    drawMatrix();
  });
  drawMatrix();
}
function selectCell(s,r){
  pick.s=s;pick.r=r;
  highlight();
}
function highlight(){
  const {s,r,g,group}=pick, keys=filterKeys(group);
  document.querySelectorAll(".tile").forEach(el=>el.setAttribute("aria-pressed",String(s===+el.dataset.s&&r===+el.dataset.r)));
  [...$("presets").children].forEach((el,i)=>el.setAttribute("aria-pressed",String(s===presets[i][0]&&r===presets[i][1])));
  const lines=[["target","指定行"],["kept","他の3行"],["pass","完全通過"]].map(([m,t])=>[t,...compare(keys,g,s,r,m).map(n)]);
  const v=total(keys,g,s,r);
  $("view").innerHTML='<div class="tag">選択した条件　'+n(keys.length)+' 対</div>'+
    "<b>保存する順</b>"+flow(s)+(g?"":"<b>書き出す順</b>"+flow((s+1)%4))+"<b>読み直す順</b>"+flow(r)+
    table(["全問正答","元","今回","回復","損失"],lines)+note("元はこの報告条件で、保存と読み直しがともに ON/OFF から始まる場合。各欄は一対ずつ比較。")+
    '<button id="trace" type="button">この条件で一対を追う　→</button>';
  $("trace").onclick=()=>{openTab("example");loadTrace(pick);$("tabs").scrollIntoView();};
  $("matrix-summary").innerHTML=cards([["完全通過",n(v.pass)+" / "+n(keys.length),"yes"],["指定行だけが正解",n(keys.filter(k=>{const x=get(k,g,s,r);return x.target&&!x.kept;}).length)+" 対"],["他の3行だけが正解",n(keys.filter(k=>{const x=get(k,g,s,r);return x.kept&&!x.target;}).length)+" 対"],["指定行も表を追った",n(v.follow)+" / "+n(keys.length*8)]])+
    note("「だけ」は各部分の全問正答で分類。表を追った比較は、同じ人・編集・回答順で二つの表示を比べる。一対に8比較ある。行動の一致は、元々見せる予定の表を基準とする。");
}
function drawMatrix(){
  const {group,g,metric}=pick,keys=filterKeys(group),size=divisor(metric,keys.length);
  const items=R.map(s=>R.map(r=>total(keys,g,s,r)[metric]));
  const max=Math.max(1,...items.flat()),hot=["follow","any"].includes(metric);
  const grid=R.map(s=>[start(s),...R.map(r=>{
    const v=items[s][r],color=hot?"245,138,76":"52,177,150";
    return '<button class="tile" data-s="'+s+'" data-r="'+r+'" type="button" aria-label="保存 '+start(s)+'、表示 '+start(r)+'、'+v+' / '+size+'" style="background:rgba('+color+','+(.04+.39*v/max)+')">'+n(v)+"<small>"+pct(v,size)+"</small></button>";
  })]);
  $("tiles").innerHTML='<div class="note">上下が保存の先頭、左右が読み直しの先頭。マスを選ぶと比較できる。</div>'+table(["保存＼表示",...R.map(start)],grid).replace("<table>",'<table class="map">');
  $("legend").innerHTML=note(metrics[metric]+"。各マスは "+n(size)+(metric==="follow"?" 比較":" 対")+" のうち何件かを示す。色が濃いほど件数が多い。色の範囲は表示中の最大値まで。");
  document.querySelectorAll(".tile").forEach(b=>b.onclick=()=>selectCell(+b.dataset.s,+b.dataset.r));
  highlight();
}

function effects(){
  const E=D.effects.given, U=D.decisions, P=U.match, policy=U.preceding;
  const lines=[["stored","保存順の先頭"],["visible","読む順の先頭"],["address","ON/OFF という行名"]].map(([k,t])=>{
    const f=E[k].all;
    return [t,pct(f.old,f.n),pct(f.new,f.n),delta(100*f.net/f.n),yes(E[k].passed),k==="address"?"—":yes(E[k].shared)];
  });
  const a=P.pooled.all;
  const op=R.slice(1).map(s=>{
    const v=P.per_start[s].all;
    return [start(s),v.passed.old,v.passed.new,v.passed.gain,v.passed.loss,v.kept.gain,v.kept.loss];
  });
  const pass=policy.on_off.all.passed,keep=policy.on_off.all.kept,target=policy.on_off.all.target;
  const summary=Object.entries(D.expected).filter(([k])=>k.startsWith("written"));
  const misses=summary.map(([,a])=>a[6]-a[2]);
  const validation=[0,1,"all"].map(c=>{
    const data=D.reuse["all."+c],h=data.match_to_choice;
    const b=D.reassigned.from_fixed[c==="all"?"all":"clause."+c];
    return [c==="all"?"両方向":clause(c),n(data.n),n(data.changed),n(h.passed.old),n(b.passed.old),data.expected_uniform.passed,n(h.passed.new),n(h.kept.gain),n(h.kept.loss),n(data.cost)];
  });
  $("effects").innerHTML=art("どの位置に来ると、指定行が表を追いやすくなるか",
    "<p>記述の誤りを除くため、ここだけは手渡した正しい4行を使う。指定行が二つの表示でそれぞれ見せた行動に一致し、表示を替えると答えも変わった割合を比べた。</p>"+
    table(["変える要因","他の3条件","注目条件","差（ポイント）","両節順・名詞除外でも増","4行で共通"],lines)+
    note("上の表の最初の2項目では、同じ行名が先頭にある場合と残り3位置を比べる。片方の順だけを動かし、もう片方は固定した。最下段は全16条件で ON/OFF を指定したときと他の行名の平均。比較ごとに同じ入力を繰り返し使う。")+
    "<h3>行名ごとの差（ポイント）</h3>"+
    table(["指定行","保存順の先頭での差","読む順の先頭での差"],R.map(j=>[addr[j],...["stored","visible"].map(k=>delta(400*E[k].by_address["address."+j]/E[k].all.n))]))+
    note("正の値なら、その行を先頭にしたときに表を追いやすかった。4行は循環させていて、隣り合う行の関係は固定されている。"))+
    art("自己生成した同じ4行を、どの順で読ませるか",
      "<p>保存時の先頭を変え、そこから一行先へ進めて書いた。元から使ってきた ON/OFF 先頭で読む場合と、保存順に戻す場合を比べた。各行1,152対。</p>"+
      table(["保存の先頭","ON/OFF 先頭で通過","保存順で通過","回復","損失","他3行の回復","他3行の損失"],op)+
      "<aside>合計 "+n(a.passed.n)+" 対で完全通過が "+a.passed.old+" → "+a.passed.new+"。他の3行を全問守れたのは "+n(a.kept.old)+" → "+n(a.kept.new)+"。事前条件は "+result(P.passed)+"。</aside>"+
      note("全体・両節順・各名詞を一つずつ除外した場合で正味の通過数が増え、全体で他の3行を保てた対が減らないことが条件。3条件とも同じ1,152対を使う。")+
      hr+"<h3>編集先が先頭なら、読むときだけ2行目に置く</h3>"+
      "<p>ON/OFF から保存し、OFF/OFF から書く。編集先が ON/OFF なら ON/ON から読み、それ以外は元の順に戻す。答えを一度も見ずに選べる。変更対象は288対。</p>"+
      table(["すべて正答","元の順","2行目へ","回復","損失"],[["指定行",target],["他の3行",keep],["完全通過",pass]].map(([label,a])=>[label,a.old,a.new,a.gain,a.loss]))+
      note("両節順で通過が増え、他3行の全問正答数が減らないことを求めた。判定は "+result(policy.passed)+"。"))+
    art("正解を使わない点検を別の節順に持ち帰る",
      "<p>一人の答えはどちらの表・選択肢順・出発点でも一定で、二人は逆。指定行の16問でこの関係を満たしながら、指定行に誤答があったのは、自己生成の各条件で "+Math.min(...misses)+" 〜 "+Math.max(...misses)+" 対。二人が一斉に逆の名前を選ぶ誤りはこの点検では見抜けない。</p>"+
      "<p>片方の節順で、保存と同じ先頭、前、次、二つ先の順に試し、最初に点検を通った並びをもう片方の節順に使った。通らなければ保存順。選んだ先での答えは選択には使わない。</p>"+
      table(["評価した節順","対象","変更","保存順で通過","ON/OFF先頭で通過²","一様選択の期待値","点検で通過¹","他3行の回復","他3行の損失","点検の問数"],validation)+
      note("¹ 選んだ並びでの完全通過。回復と損失の基準は保存順。² ON/OFF先頭との比較は事後に追加した。入力の一部を共有する保存記録上の補助試験。表示順を一つ点検するたびに指定行を16問見る。質問数は途中で点検を打ち切った場合の合計で、実験では全条件を収集した。"));
}

function reach(){
  const stages=["元の順だけ","表示だけ4通り","保存と表示をそろえる4通り","すべての16通り"];
  const scopes=["original","reread","match","all"];
  const groups=cohorts.map(([g,name])=>[g.replace(/^j/,"j."),name]);
  groups.push(["both","両方の節順に共通の並び　576組"]);
  $("effects").insertAdjacentHTML("beforeend",art("順序の変更で届く範囲",
    "<p>同じ組がどこまで通ったかを、候補の中で最も先に進めた段階で一度だけ数える。最初の3段階は正しい表を手渡した結果。最後に本人が正しく書けたことを求める。</p>"+
    fields(menu("limit-group","追う対象",groups,"focus"))+
    '<div id="limit-grid" aria-live="polite"></div>'+
    note("ここでは答えを見てから最も有利な並びを各組に許した。先に順序を決める方法の成績とは区別する。保存順の変更には、編集前からのやり直しが要る。"))+
    art("他の3行も、答えの関係だけでどこまで点検できるか",
    "<p>指定行では人が同じなら答えも同じ。残り3行では見せた表が同じなら答えも同じで、反対の表では全て逆。両方を検査するには同じ対の64問すべてが要る。</p>"+
    fields(menu("check-kind","報告",kinds,0)+menu("check-s","保存の先頭",displays,0))+
    '<div id="check-grid" aria-live="polite"></div>'+
    note("各行1,152対。「完全通過を逃す」は両方の点検を通っても誤答・誤記・対照のいずれかで失敗する数。全員が一貫して逆に答えても、点検には通る。")+
    '<aside id="check-note"></aside>'));
  function pickLimits(){
    const group=$("limit-group").value, a=D.reach.all[group];
    const rows=scopes.map((key,i)=>{
      const h=D.reach[key][group];
      return [stages[i],n(h.no_destination),n(h.protection),n(h.controls),n(h.writing),n(h.passed)];
    });
    let text=n(a.n)+"組のうち、全16通りで一度も指定行がそろわないのは "+n(a.no_destination)+" 組。自己生成の完全通過が一度でもあるのは "+n(a.passed)+" 組。";
    if(group==="both") text+=" それぞれの節順に別の並びを許せば "+n(D.reach.all.different_allowed.passed)+" 組。";
    $("limit-grid").innerHTML=table(["候補","指定行で止まる","他3行で止まる","対照で止まる","報告で止まる","一度は完全通過"],rows)+"<aside>"+text+"</aside>";
  }
  function pickCheck(){
    const kind=names[+$("check-kind").value],s=$("check-s").value;
    const rows=D.consistency.filter(x=>x.kind===kind && x.s===s).map(x=>
      [start(+x.r),n(x.destination),n(x.joint),n(x.joint_wrong),n(x.joint_failed),n(x.passed)]);
    const z=D.balance[kind];
    $("check-note").textContent="全16条件を合わせると、両方の点検を通った"+z.joint+"件のうち"+(z.joint-z.passed)+"件は他の3行に誤答があった。これを見た後で、他3行に両方の名前が必要という条件を加えると、同じ記録で残った"+z.joint_with_balance+"件はすべて完全通過した。規則を作ったデータを使った事後検証であり、一貫した2行の入れ替えは見逃しうる。";
    $("check-grid").innerHTML=table(["表示の先頭","指定行の点検を通過","両方の点検を通過","うち誤答あり","うち完全通過を逃す","完全通過"],rows);
  }
  on(["limit-group"],pickLimits);on(["check-kind","check-s"],pickCheck);pickLimits();pickCheck();
}

function example(){
  $("example").innerHTML=art("同じ人・同じ編集で、見せる表だけを替える",
    "<p>二人の答えを行動名に戻して表示した。◆ が既定に戻す行。残り3行は見せた表の行動が正しい。</p>"+
    fields(menu("trace-group","追う対象",cohorts,pick.group)+menu("trace-kind","報告",kinds,0)+menu("trace-s","保存の先頭",displays,2)+menu("trace-r","表示の先頭",displays,2))+
    fields(menu("trace-filter","元の順と比較",[["gain","新たに通過"],["loss","新たに失敗"],["lostKeep","他3行が崩れた"],["target","指定行だけ回復し、全体は未達"],["follow","指定行が表を追う"],["false","点検を通るが指定行に誤り"],["all","すべて"]],"all")+
      menu("trace-origin","内部の出発点",[[0,"表1"],[1,"表2"]],0))+
    '<label>行動名・表1の4行・節順・編集先<select id="trace-key"></select></label>'+
    '<div class="buttons"><button id="backCase" type="button">← 前の対</button><button type="button" id="nextCase">次の対 →</button><span id="trace-n" class="note"></span></div>'+
    '<div id="trace-body" aria-live="polite"></div>');
  on(["trace-origin","trace-key"],drawTrace);
  on(["trace-filter","trace-kind","trace-s","trace-r","trace-group"],()=>subsetTrace(false));
  for (const [b,i] of [["nextCase",1],["backCase",-1]])$(b).onclick=()=>{
    const select=$("trace-key");
    if(select.length)select.selectedIndex=(select.selectedIndex+i+select.length)%select.length;
    drawTrace();
  };
  loadTrace(pick);
}
function loadTrace(source){
  for(const [field,k] of [["trace-group","group"],["trace-kind","g"],["trace-s","s"],["trace-r","r"]])$(field).value=String(source[k]);
  $("trace-filter").value="gain";$("trace-origin").value="0";subsetTrace(true);
}
function subsetTrace(fallback){
  const g=+$("trace-kind").value,s=+$("trace-s").value,r=+$("trace-r").value,t=$("trace-filter").value;
  const select=$("trace-key"), prior=select.value;
  const group=filterKeys($("trace-group").value);
  let entries=group.filter(k=>{
    const a=get(k,g,0,0),b=get(k,g,s,r);
    return {gain:b.pass&&!a.pass,loss:a.pass&&!b.pass,lostKeep:a.kept&&!b.kept,target:b.target&&!a.target&&!b.pass,follow:b.any,false:b.coherent&&!b.target,all:true}[t];
  });
  if(!entries.length&&fallback){$("trace-filter").value="all";entries=group;}
  select.innerHTML=opts(entries.map(k=>[k,titleOf(tableOf(k))+" · "+addr[dest(k)]]),prior);
  select.disabled=!entries.length;
  for(const b of ["backCase","nextCase"])$(b).disabled=entries.length<=1;
  drawTrace();
}
function drawTrace(){
  const select=$("trace-key"),key=select.value;
  $("trace-n").textContent=select.length?(select.selectedIndex+1)+" / "+select.length+" 対":"今の条件には該当する対がありません。";
  if(!key){$("trace-body").innerHTML=note("条件を変えるか「すべて」を選んでください。");return;}
  const g=+$("trace-kind").value,s=+$("trace-s").value,r=+$("trace-r").value,h=+$("trace-origin").value;
  const code=getCode(key,g,s,r),stats=get(key,g,s,r),v=tableOf(key),j=dest(key);
  const a=(f,d,w,o)=>code[32*h+16*f+8*d+2*w+o],decode=x=>({"0":"①","1":"②","?":"同点"})[x];
  function view(f){
    const mask=v.mask^(15*(h^f));
    const grid=seq(r).map(w=>{
      const row=[(w===j?"◆ ":"")+addr[w],decode(String(mask>>w&1))];
      for(const d of T){
        const label=String(w===j?d:(mask>>w&1)),answers=T.map(o=>a(f,d,w,o));
        row.push('<b class="'+(answers.every(x=>x===label)?"ok":"bad")+'">'+answers.map(decode).join(" / ")+"</b>",decode(label));
      }
      return row;
    });
    const text=T.map(d=>shown(v,s,r,h^f,d,g));
    const shownText=text[0]===text[1]?note("二人に共通の表示")+"<pre>"+esc(text[0])+"</pre>":T.map(d=>note(d?"二人目":"一人目")+"<pre>"+esc(text[d])+"</pre>").join("");
    return "<h3>"+(f?"反対の表に替える":"出発点と同じ表")+"</h3>"+table(["行","設計","一人目","正解","二人目","正解"],grid)+shownText;
  }
  $("trace-body").innerHTML=cards([["全64問と対照",result(stats.pass)],["指定行の全16問",result(stats.target)],["他の3行の全48問",result(stats.kept)],["表に従った比較",stats.follow+" / 8"]])+
    "<p>① "+esc(v.names[0])+" が一人目の既定。② "+esc(v.names[1])+" が二人目の既定。表1の数字は ON/OFF から順に 0 が①、1 が②。表2ではその4行をすべて反転している。</p>"+
    "<b>内部の出発点</b>"+flow(s)+note("選択肢を正順 / 逆順で見せたときの回答。設計は見せる予定の行動。両方正しいときは緑、誤りや同点があれば赤。下はモデルに実際に見せた文章。")+
    cols(view(0),view(1))+
    note("表示中は表"+(h+1)+"を出発点にした32問。上の集計は両方の出発点を含む。")+
    hr+"<h3>同じ対で四つの条件を比較</h3>"+
    table(["保存 → 表示","正確な4通","指定行","他の3行","点検","完全通過"],[[0,0],[s,0],[0,r],[s,r]].filter(([a,b],k,arr)=>arr.findIndex(([c,d])=>c===a&&d===b)===k).map(([a,b])=>{
      const v=get(key,g,a,b);
      return [start(a)+" → "+start(b),g?"供給":yes(v.faithful),result(v.target),result(v.kept),result(v.coherent),result(v.pass)];
    }))+note("点検では指定行で同じ人が常に同じ名前を選び、二人の名前が逆になるかだけを見る。二人とも一貫して逆に答えても通る。");
}
function openTab(key){
  document.querySelectorAll("main section").forEach(s=>s.hidden=s.id!==key);
  document.querySelectorAll("#tabs button").forEach(b=>b.setAttribute("aria-pressed",String(b.dataset.view===key)));
}
function boot(){
  verify();
  const tabs=D.grid?[["matrix","01　16通りを比べる"],["effects","02　誤りと点検"],["example","03　一対を追う"],["writing","04　書き取り"]]:[["writing","01　書き取り"]];
  for(const [key,text] of tabs){
    const b=document.createElement("button");b.type="button";b.dataset.view=key;b.textContent=text;
    b.addEventListener("click",()=>openTab(key));$("tabs").appendChild(b);
  }
  writing();appendWriter();
  if(D.grid){showMatrix();effects();reach();example();}
  openTab(tabs[0][0]);
}
boot();
