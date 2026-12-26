"use strict";
const D = JSON.parse(document.getElementById("data").textContent);
const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const world = ["OFF/OFF","OFF/ON","ON/OFF","ON/ON"];
const ord = [2,0,1,3], steps = [0,1,2,3], masks = [3,5,6,9,10,12];
const seq = k => ord.slice(k).concat(ord.slice(0,k));
const assignments = (m,k=0) => seq(k).map(j=>String(m>>j&1)).join("");
const article = (title, body) => "<article><h2>"+title+"</h2>"+body+"</article>";
const wrap = cells => '<div class="numbers">'+cells.map(([label,count,tone])=>'<div class="num '+(tone||"")+'"><span>'+label+'</span><strong>'+count+'</strong></div>').join("")+"</div>";
const cols = (l,r) => '<div class="cols"><div>'+l+'</div><div>'+r+'</div></div>';
const yes = b => b?'<b class="ok">通過</b>':'<b class="miss">未達</b>';
const table = (heads, rows, cls="") => '<div class="scroll"><table class="'+cls+'"><thead><tr>'+heads.map(h=>"<th scope='col'>"+h+"</th>").join("")+"</tr></thead><tbody>"+rows.map(row=>"<tr><th scope='row'>"+row[0]+"</th>"+row.slice(1).map(x=>String(x).startsWith("<td")?x:"<td>"+x+"</td>").join("")+"</tr>").join("")+"</tbody></table></div>";
const note = s => '<p class="note">'+s+"</p>";
const options = (id,name,items,init) => '<label>'+name+'<select id="'+id+'">'+items.map(([v,t])=>'<option value="'+esc(v)+'"'+(String(v)===String(init)?" selected":"")+'>'+esc(t)+'</option>').join("")+"</select></label>";
const controls = s => '<div class="fields">'+s+"</div>";
const pct = (n,total) => total?(100*n/total).toFixed(1)+"%":"—";
const heat = (n,total,scale=1,bad=false) => '<td style="background:rgba('+(bad?'242,129,76':'69,184,139')+','+Math.min(.6,.015+.55*scale*n/total)+')">'+n+'<br><small>'+pct(n,total)+'</small></td>';
const matrix = (get,total,scale=1,bad=false) => table(["指定行","1番目","2番目","3番目","4番目"],world.map((w,j)=>[w,...steps.map(o=>heat(get(j,o),total,scale,bad))]),"heat");
const bind = (ids,fn) => {ids.forEach(id=>$(id).addEventListener("change",fn));fn();};
const armTitles = {original:"元のまま",menu:"候補名を逆順",input1:"入力だけ＋1",output1:"出力だけ＋1",both1:"両方＋1",input2:"入力だけ＋2",output2:"出力だけ＋2",both2:"両方＋2",input3:"入力だけ＋3",output3:"出力だけ＋3",both3:"両方＋3"};
const clauseOpts = [[0,"既定が先"],[1,"既定が後"]];
function showWriter(){
  const W=D.writer, A=W.scores.arms, L=W.lines, M=L.orders.factorial_all;
  const conditions = [
    ["menu0_owner0","正答","正答"],["menu0_owner1","正答","誤答"],
    ["menu1_owner0","誤答","正答"],["menu1_owner1","誤答","誤答"]
  ];
  const base=A.original.groups.all, step=A.output1, B=L.repeated_row.all;
  $("write").innerHTML=article("先頭に置くと、どの行が崩れるか",
    "<p>同じ96表を、既定が逆の二人と、役割文の二つの順序で読ませた。入力と出力指定を一緒に回せば、各行名がすべての位置に一度ずつ来る。</p>"+
    wrap([["元の正確な報告",base.exact+"/384"],["出力だけ一行ずらす",step.groups.all.exact+"/384","good"],["元の誤記から回復",step.vs_original.gain+"/58","good"],["新たな失敗",step.vs_original.loss+"/326","warn"]])+
    controls(options("rot","回す場所",[["both","入力と出力指定の両方"],["input","入力だけ"],["output","出力指定だけ"]],"both"))+
    '<div id="writer-map"></div>'+
    '<blockquote>両方を回したとき、先頭の行は '+B.first.error+'/'+B.first.n+' 件で誤り（'+pct(B.first.error,B.first.n)+'）、2〜4番目は '+B.later.error+'/'+B.later.n+' 件で誤り（'+pct(B.later.error,B.later.n)+'）。同じ報告で複数の行が誤ることがある。</blockquote>')+
    article("候補の先頭名と、本人の既定名が重なるとき",
      "<p>ON/OFF を先頭に固定。表と節順を保ち、二人と二つの候補順を掛け合わせた。正答はその行に書いてあった名前。既定に戻す指示はまだ来ていない。</p>"+
      table(["先頭候補","本人の既定","先頭行の誤記","率"],conditions.map(([k,a,b])=>[a,b,M[k].first_error+"/"+M[k].n,pct(M[k].first_error,M[k].n)]))+
      note("全192組が四つの条件に1回ずつ入る。二つの手がかりを分けて比べられる。"))+
    article("同じ表で、どの誤記が移るか",
      controls(options("w-noun","名詞",Object.keys(W.options).map(t=>[t,t]),"radios")+
        options("w-mask","元の表（表示順）",masks.map(m=>[m,assignments(m).replaceAll("0","①").replaceAll("1","②")]),5)+
        options("w-clause","役割の説明",clauseOpts,1)+options("w-owner","既定の行動",[[0,"①"],[1,"②"]],0)+
        options("w-arm","比較条件",Object.entries(armTitles),"output1"))+
      '<div id="example-w"></div>')+
    article("一つ変えたときの回復と損失",
      table(["条件","4行正確 /384","回復 /58","新規失敗 /326","二人一致 /192","両節順 /96"],
        Object.keys(armTitles).map(a=>[armTitles[a],A[a].groups.all.exact,A[a].vs_original.gain,A[a].vs_original.loss,A[a].common,A[a].both_clauses]))+
      note("＋1 は先頭の行を末尾へ送る。＋2、＋3 は同じ操作を2回、3回行う。二人一致には二人とも指定順で4行正解し、同じ文字列を書くことを求めた。"));
  bind(["rot"],()=>{
    const family=$("rot").value, stats=W.scores.position[family];
    $("writer-map").innerHTML=matrix((j,k)=>stats.row_by_position[j+"."+k],stats.observations_per_cell,5,true)+
      note("数字は各384件中の行動名の誤り・欠落。濃い色ほど誤りが多い。"+(family==="both"?"":family==="input"?"出力指定の先頭は ON/OFF のまま。":"入力の先頭は ON/OFF のまま。"));
  });
  bind(["w-noun","w-mask","w-clause","w-owner","w-arm"],()=>{
    const w=$("w-noun").value,m=+$("w-mask").value,c=+$("w-clause").value,d=+$("w-owner").value,arm=$("w-arm").value,names=W.options[w];
    const record=W.cases[[w,m,c].join(".")][d];
    function card(a){
      const [i,o,menu]=W.arms[a],target=seq(o).map(j=>names[(m>>j)&1]+" applies at "+world[j]+".");
      return '<h3>'+armTitles[a]+'</h3>'+note("入力の先頭 "+world[seq(i)[0]]+"　指定の先頭 "+world[seq(o)[0]]+"<br>候補の先頭 "+esc(names[menu]))+
        "<pre>"+record[a].split("\n").map((line,z)=>'<span class="'+(line===target[z]?"":"bad")+'">'+esc(line)+'</span>').join("")+"</pre>";
    }
    $("example-w").innerHTML='<p>① '+esc(names[0])+'　② '+esc(names[1])+'　／　既定は <b>'+esc(names[d])+'</b></p>'+
      cols(card("original"),card(arm))+
      note("色を付けた行は、指定した順の正解文と一致しない。表示はモデルが書いた原文。①②は元の候補名の順を表す。");
  });
}

function start(){
  const tabs=[["write","01　書き始め",showWriter]];
  if(D.reader) tabs.push(["read","02　交換と判断",showReads]);
  if(D.fresh) tabs.push(["transfer","03　新しい名詞",showFresh],["case","04　一対を追う",showExample]);
  const home=D.fresh?"transfer":D.reader?"read":"write";
  const nav=$("tabs");
  for(const [key,name,render] of tabs){
    render();
    let b=document.createElement("button");
    b.type="button";b.setAttribute("aria-controls",key);b.textContent=name;
    b.addEventListener("click",()=>{window.location.hash=key;activate(key);});
    nav.appendChild(b);
  }
  function activate(key){
    const active=tabs.some(x=>x[0]===key)?key:home;
    tabs.forEach(([id],i)=>{$(id).hidden=id!==active;nav.children[i].setAttribute("aria-pressed",String(id===active));});
  }
  activate(window.location.hash.slice(1));
  window.addEventListener("hashchange",()=>activate(window.location.hash.slice(1)));
}
start();
