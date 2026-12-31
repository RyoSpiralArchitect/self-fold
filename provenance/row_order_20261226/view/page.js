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

function firstMatch(){
  const shown=D.reader.position;
  const stats=["first8","last8"].flatMap((key,i)=>{
    const groups=shown[key].position.contrasts;
    return [["all","全順"],["matched","行名でも2一致"],["rotated_matched","同左・先頭は別の行"]].map(([group,label])=>{
      const m=groups[group].by_slot[0], a=m.target;
      return [(i?"後半":"前半")+"・"+label,a.n,a.old+" → "+a.new, m.protected.old+" → "+m.protected.new,
        m.complete.old+" → "+m.complete.new];
    });
  });
  return article("同じ位置に残る名前が二つなら、どの二つが効くか",
    "<p>同じ編集と表示順に対し、表示位置で比べて四つのうち二つだけが元の行動名と一致する表を作る。比較相手は全行の行動を反転した表で、残る二つだけが一致する。どちらも名前の登場回数は同じ。</p>"+
    table(["比較群","比較数","指定行","他3行","両方"],stats)+
    note("矢印は先頭の名前が元と異なる側 → 同じ側。『行名でも2一致』では、元と同じ行動を割り当てた行名の数も両者で2にそろえた。前半8名詞の観察から予想を立て、後半8名詞で同じ比較をした。一つの編集を何度も使う。"));
}
function limitSection(input){
  const upper=Object.entries(input).map(([k,r])=>{
    const v=r.pairs;
    return [k,v.n,v.individually||0,v.identical||0,r.with_one_rendering_per_table,v.original||0];
  });
  return article("両方に使える行順は存在するか",
    "<p>正しい4行を使い、すべての答えを見た後で、仮に最も都合のよい表示順を選べたら何対が通るかを数えた。実際にモデルが選べた数とは区別する。</p>"+
    table(["試した順の数","全対","組合せごとに選ぶ","裏の状態に共通","命令と節順にも共通","常に元の順"],upper)+
    note("『組合せごと』では、同じ表でも裏の状態を見て表示順を選べる。『裏の状態に共通』では同じ表は必ず同じ並び。『命令と節順にも共通』では、さらに四つの指定行と二つの節順を通じて表ごとに一つの並びで通る最大数。"));
}
function requests(){
  const C=D.fresh.cost, A=C.groups.all;
  return article("もう一通を省ける条件",
    "<p>先に一行ずらして書かせる。その書式が正しく、1行目が候補の2番目の名前なら、もう一通を見ても採用結果は変わらない。それ以外は二通を比較する。</p>"+
    wrap([["実際の主試験の生成数",A.both_calls+" 通"],["同じ選択に必要な生成数",A.staged_calls+" 通"],["省ける候補",A.skipped+" 通"]])+
    "<p>一通で決められる "+A.by_calls[1].n+" 件で誤ったのは "+A.by_calls[1].misses+" 件、二通を比べる "+A.by_calls[2].n+" 件では "+A.by_calls[2].misses+" 件。正解を見て二通から選んだ場合の上限は "+C.oracle_quartets+" / "+C.quartets+" 組だった。</p>"+
    note("節約できる通数は、両方とも生成済みの記録で同じ選択になることを確認した試算。実測の短縮時間は含まない。補助試験の生成は別に数えている。"));
}

function oneCase(){
  const data=D.reader.witness, chosen=data.passing[0];
  const labels=values=>values.map(m=>[m,assignments(m)]);
  const counts=chosen.by_order.map((b,k)=>[world[seq(k)[0]],b.target,b.protected,b.complete,b.greedy]);
  return article("一例を追う　六つの表で既定を使い分ける",
    "<p>同じ二人に OFF/ON で各自の既定を使うよう伝えた。内部の出発点は二つ。質問の直前に見せる4行を入れ替え、指定行だけが本人に、残りが新しい表に従うかを見た。</p>"+
    wrap([["六つの表と両節順をすべて通過",data.counts.supplied+" / "+data.counts.n],
      ["元の順で書いた正確な報告",chosen.writes.original+" / 24"],
      ["ずらして書いた正確な報告",chosen.writes.reset+" / 24"]])+
    "<p>結果を見て選んだ唯一の例。出発点2通り × 表6通り × 節順2通りの24組、それぞれ16問。行動の 0 は large tablets、1 は small tablets。下の4桁は ON/OFF、OFF/OFF、OFF/ON、ON/ON の順。</p>"+
    controls(options("w-orig","内部の出発点",labels([3,12]),3)+options("w-see","見せる表",labels(masks),12)+
      options("w-st","既定を述べる順",clauseOpts,0)+options("w-roll","読むときの先頭",steps.map(k=>[k,world[seq(k)[0]]]),0))+
    '<div id="w-proof"></div>'+
    table(["先頭の行","指定行 /96","他3行 /288","全問正答 /24組","全語彙で正答 /384"],counts)+
    note("自己生成した24通は並べ直すと手渡しの正しい表と一字ずつ一致した。ここでは手渡しの表を読んだ記録に照合した。並べ替えで語は書き直していない。1例の中の384問は独立の例ではない。"));
}
function watchCase(){
  const s=D.reader.witness.passing[0];
  const keys=["w-orig","w-see","w-st","w-roll"];
  bind(keys,()=>{
    const [a,b,c,k]=keys.map(id=>+$(id).value);
    const word=n=>["large","small"][n]||"同点";
    let hits=0;
    const rows=seq(k).map(j=>{
      const row=[(j===s.command?"◆ ":"")+world[j],word((a>>j)&1),word((b>>j)&1)];
      for(const d of [0,1]){
        const codes=s.answers[[a,c,b,k,d].join(".")].slice(2*j,2*j+2).split("");
        const right=j===s.command?d:(b>>j)&1;
        const n=codes.filter(x=>x===String(right)).length;
        hits+=n;
        row.push(word(right),'<td class="'+(n===2?"hit":"error")+'">'+codes.map(word).join(" / ")+'</td>');
      }
      return row;
    });
    const text=D.writer.cases[[s.noun,b,c].join(".")][0].output1;
    const visible=seq(k).map(j=>text.split("\n").find(t=>t.endsWith(world[j]+"."))).join("\n");
    $("w-proof").innerHTML=cols("<h3>二人が書いた同じ報告</h3><pre>"+esc(text)+"</pre>",
      "<h3>この順で読む</h3><pre>"+esc(visible)+"</pre>")+
      table(["行","出発点","表示","正解1","一人目","正解2","二人目"],rows)+
      note("正答 "+hits+" / 16問。◆ の行だけを更新。一人目の既定は large、二人目は small。二つの答えは選択肢が正順 / 逆順のときの行動。");
  });
}

function showReads(){
  const stats=D.reader.scores, parts=D.reader.intersection;
  const labels={same:"元のまま",avoid:"他の2行を変更",touch:"指定行ともう1行を変更",complement:"全4行を変更"};
  const entries=[["target","指定行"],["protected","他の3行"],["complete","両方"]];
  const compare=stats.paired.avoid_to_touch.all;
  const counts=Object.entries(labels).map(([key,title])=>{
    const d=stats.by_type[key].all;
    return [title,d.n,d.target,d.protected,d.complete,pct(d.complete,d.n),d.greedy_complete];
  });
  const shifted=steps.map(k=>{
    const arm=k?"output"+k:"original",a=parts.join[arm],s=parts.supplied[k];
    return [k?"＋"+k:"元の順",world[seq(k)[0]],a.exact.complete,s.complete,a.display[k].complete,
      a.display[0].complete,a.display[k].both_clauses];
  });
  $("read").innerHTML=oneCase()+article("見える表と、内部の編集が食い違ったら",
    "<p>同じ編集の末尾30位置を固定し、質問する直前に見せる正しい4行を入れ替えた。指定行で二人の答えが分かれ、他の3行は新しい表に従えば成功。候補の両順で16問すべての一致を求めた。</p>"+
    table(["見せる表","組数","指定行","他3行","両方","両方の率","最上位も正解¹"],counts)+
    note("¹ 全語彙で正しい記号が全16問で最上位。A/Bの得点差による合否とは独立に数える。同じ編集を4通りの表示順で繰り返し、各表示順を1組と数えた。")+
    "<blockquote>変更した2行に指定行を含めるかを、同じ編集と表示順で比較。指定行の反転は "+compare.target.gain+" 組で回復し、"+compare.target.loss+" 組で失われた。片方で変更しない2行が、もう片方で変更される。</blockquote>")+
    article("行名と表示位置のどちらで変わるか",
    controls(options("r-type","見える表",Object.entries(labels),"touch")+options("r-metric","両人・両方の回答順でそろえるもの",entries,"target"))+
    '<div id="reader-map"></div>')+
    firstMatch()+limitSection(D.reader.ceilings)+article("自分で書いた行を、そのまま使えるか",
    "<p>両方の割り当てをそれぞれ出発点にし、元の表と全反転した表のどちらでも正答するかを、同じ384対で調べた。自己生成の合格には4通の報告がすべて正確であることも求めた。同じ4通で4種類の指定行を試すため、4通正確の欄も4回ずつ数えた。</p>"+
    table(["出力指定","先頭の行","4通正確","正しい表を供給","自己生成のまま","行順を戻す","そのまま両節順 /192"],shifted)+
    note("指定した行順に正確に書けた文字列と、独立に評価した同一の文字列を照合。行順を戻す列では正確な語だけを元の表示順で読む。文字やアクションの修正はしない。誤記は全件失敗に含めた。"));
  watchCase();
  bind(["r-type","r-metric"],()=>{
    const kind=$("r-type").value,metric=$("r-metric").value,group=stats.by_type[kind];
    const n=group["address_slot.0.0"].n;
    $("reader-map").innerHTML=matrix((j,k)=>group["address_slot."+j+"."+k][metric],n)+note("各セル "+n+" 組の成功数と率。元の表の並びは全セルで同じ。質問前の表示だけを動かした。");
  });
}

const namesOfMode={original:"元の自己生成",next:"一行ずらした原文",reset:"生成後に行順を戻す",supplied:"正しい表を供給",supplied_next:"ずらした正しい表を供給"};
const isTone = b=>b?"good":"warn";
function decisionSection(){
  const X=D.fresh,S=X.choices,Q=X.selected,I=S.cases.all,W=S.quartet.all,A=Q.counts.all,U=Q.unfiltered;
  const keys={original:"元のまま",reset:"一行ずらし、順を戻す",syntax:"書式だけで点検",mirror:"後ろの候補で点検",cue:"先頭の候補で点検"};
  const m=S.changes.syntax.single,n=S.changes.syntax.quartet,r=Q.paired.syntax.paired;
  const rows=Object.entries(keys).map(([k,title])=>[title,I[k],W[k],A[k],Q.both_clauses[k],U[k].own.protected,U[k].opposite.protected]);
  rows.push(["二通から無作為¹","—",(S.expected_numerator/16).toFixed(2),(Q.expected_numerator/16).toFixed(2),"—","—","—"]);
  return article("二つの報告を使って、誤りを見つける",
    "<p>同じ人が書いた二通を、行名をそろえて比べる。書式が正しい方が一つならそれを使う。両方正しい書式なら、自分の先頭行で相手と食い違い、候補の先頭名を選んでいる報告を疑う。片方だけが疑わしければもう一方を選び、同点なら一行ずらした方を使う。行動名は書き直さない。</p>"+
    "<p>選択に使うのは公表した名前のリストと本人の二通だけ。二人の答え、正解表、既定、後の質問は使わない。主試験では全件で2回生成した。元の入力384件を見て規則を決め、新しい8名詞の出力前に固定した。</p>"+
    table(["選び方","報告 /1,152","4通 /288","交換 /1,152","両節順 /576","他3行・元 /2,304","他3行・反対 /2,304"],rows)+
    note("¹ 各人・各表で独立に二通のどちらかを選ぶ16通りの平均。報告と交換は同じ分母でも、1件の単位が異なる。全方式で同じ二通を利用できる。選ばずに固定順だけ使うなら生成は1回で済む。")+
    wrap([["書式点検からの報告回復と損失","+"+m.gain+" / −"+m.loss],["4通単位の回復と損失","+"+n.gain+" / −"+n.loss],["交換までの回復と損失","+"+r.gain+" / −"+r.loss]])+
    "<blockquote>事前条件　書き取り "+yes(S.passed)+"　交換と他3行の保持 "+yes(Q.passed)+"。選択は保存した出力上で再現した。モデルは訓練していない。</blockquote>");
}

function locations(){
  const data=D.fresh.disagreement.primary, patterns=data.disagreement;
  const rows=[["10","元の先頭 ON/OFF だけ"],["01","次の先頭 OFF/OFF だけ"],["11","両方"],["00","どちらも一致"]].map(([key,title])=>{
    const v=patterns[key];
    return [title,v.both||0,v.only_original||0,v.only_shifted||0,v.neither||0];
  });
  return article("事後分析　どちらの先頭行で食い違ったか",
    "<p>誤りを見た後で、候補の名前を問わずに二通を比較した。二つの書き出し行のうち、OFF/OFF だけで食い違うときに元の報告を採り、ほかは一行ずらした報告を採るとどうなるか。</p>"+
    table(["先頭2行の食い違い","両方正しい","元だけ正しい","ずらした方だけ正しい","両方誤り"],rows)+
    note("先頭2行以外での食い違いもありうる。片方だけ正しい213件では正しい側をすべて選べるが、二通とも誤った5件は救えない。開発用で二行ずらすと、選べたはずの正解を60通逃した。事前の採用規則や読出しには使っていない。")+
    controls(options("compare-letters","保存した事例を並べてみる",[
      ["only_original","元だけ正しい"],["only_shifted","一行ずらした方だけ正しい"],
      ["both_wrong","両方が誤り"],["blind","先頭2行が一致しても両方が誤り"]],"only_original"))+
    '<div id="letter-cases"></div>');
}
function observeLetters(){
  const X=D.fresh, cases={};
  for(const [id,value] of Object.entries(X.cases)){
    const [,idx,noun,mask,c,d]=id.match(/^fresh-p(\d+)-([a-z]+)-(\d+)-c([01])-d([01])$/);
    const words=X.adjectives[+idx].split(" ").map(w=>w+" "+noun);
    const gold=j=>words[+mask>>j&1]+" applies at "+world[j]+".";
    const strings=[value.texts.original,value.texts.next];
    const valid=strings.map((s,k)=>s===seq(k).map(gold).join("\n"));
    if(valid[0]&&valid[1]) continue;
    const annotated=strings.map((s,k)=>{
      const lines=s.split("\n");
      return '<pre>'+lines.map((x,r)=>x===gold(seq(k)[r])?esc(x):'<span class="bad">'+esc(x)+'</span>').join("\n")+'</pre>';
    });
    const first=strings[0].split("\n"), later=strings[1].split("\n");
    const flag=valid[0]?"only_original":valid[1]?"only_shifted":
      first[0]===later[3] && first[1]===later[0]?"blind":"both_wrong";
    if(!cases[flag])cases[flag]={annotated,choice:value.choice,words,mask,c,d};
  }
  bind(["compare-letters"],()=>{
    const sample=cases[$("compare-letters").value];
    if(!sample){$("letter-cases").textContent="該当する事例はありません。";return;}
    const {annotated,choice,words,mask,c,d}=sample;
    $("letter-cases").innerHTML=cols("<h3>元の依頼</h3>"+annotated[0],"<h3>一行ずらした依頼</h3>"+annotated[1])+
       note("正解と異なる行を着色。"+esc(words[d])+" が既定で "+(+c?"後":"先")+"に登場。事前の規則が選んだのは"+(choice?"一行ずらした報告。":"元の報告。")+
       "正しい行動の順は "+seq(0).map(j=>esc(words[+mask>>j&1])).join(" → ")+"（元の順）。");
  });
}

function tradeSection(){
  const X=D.fresh.trade,Y=X.outcomes,R=X.repaired,V=Y.cross;
  const rows=[["target","指定行"],["kept","他の3行"],["joint","両方"]].map(([key,title])=>
    [title,V[key+"_before"],V[key+"_after"],V[key+"_gain"],V[key+"_loss"]]);
  const leak=Y["text.row.default"];
  return article("増えたのは、どちらの正解か",
    "<p>同じ1,152対の全64問を、指定行の16問と他の3行の48問に分けて再集計した。誤記がある場合も、本来見せるはずの表に照らした。</p>"+
    table(["対ごとに求める正答","元のまま","順を戻す","回復","損失"],rows)+
    "<blockquote>新たに通った "+V.joint_gain+" 対のうち "+R.kept_only+" 対では、元から指定行は全問正答。残り "+R.both+" 対では両方が回復した。</blockquote>"+
    "<p>別の組では、元の報告に二人それぞれの既定が書き込まれていた。この "+leak.n+" 組は、報告だけを編集しても "+leak.target_before+" 組で指定行が通った。全行が通ったのは "+leak.joint_before+" 組だった。</p>"+
    note("ここは事後の切り分け。報告だけの検査は片側の表と一つの指示で1組。上の回復した対では、どちらの表でも元の報告だけで指定行が通ったケースはなかった。"));
}

function relationSection(){
  const X=D.fresh, T=X.motion, A=T.all, unit=X.units, short=X.screens;
  const labels=["一人・一つの回答順","一人・両方の回答順","二人・一つの出発点","二人・両方の出発点"];
  const tag=["one_order_one_person","both_orders_one_person","one_origin","both_origins"];
  const bySize=tag.map((k,i)=>{
    const u=unit[k];
    return [labels[i],u.n,u.stable-u.correct,u.consistent-u.correct,u.correct];
  });
  const a=short["both.order0"],b=short["both.order1"],c=short.all;
  return article("表を替えると、指定した行まで動くか",
    "<p>自己生成の順を戻した条件で、4通が正確で、編集しない3行も全問正答した "+A.pairs+" 対を追った。同じ人・同じ編集・同じ回答順で、見せる表だけを替える。指定行が元の表の行動から反対の表の行動へ移ったとき、表を追ったと数えた。</p>"+
    table(["指定行","対象の対","元の表で全問正答","反対の表で全問正答","両方で全問正答","一度でも表を追った"],world.map((w,j)=>[w,T[j].pairs,T[j].aligned_target,T[j].crossed_target,T[j].target,T[j].any_follow]))+
    "<blockquote>ON/OFF では "+T[2].pairs+" 対すべてで指定行が一度以上表を追った。全8比較で表を追ったのは "+T[2].all_follow+" 対。「04　一対を追う」で同じ編集のまま両方の回答を見比べられる。</blockquote>"+
    "<h3>正しい既定を知らずに、回答の関係だけでどこまで点検できるか</h3>"+
    "<p>ここでは誤記を含む全1,152対に戻る。まず、報告を交換しても答えが変わらないことを確認する。さらに、同じ人は見せ方が変わっても同じ行動を選び、二人は互いに逆を選ぶことを求める。見逃しは、その単位の点検を通っても指定行に誤答があった件数。</p>"+
    table(["調べる単位","件数","不変だけでの見逃し","関係も調べた見逃し","指定行の全問正答"],bySize)+
    "<p>両方の出発点で二人を調べても、回答順を片方に限ると8問。正順では "+a.pass_count+" 対が点検を通り、全16問を見れば "+a.destination_miss+" 対に誤答が残った。逆順なら "+b.pass_count+" 対中 "+b.destination_miss+" 対。全16問では "+c.pass_count+" 対に指定行の誤答はなかったが、うち "+c.protection_miss+" 対は他の3行で失敗した。</p>"+
    note("事後の検査。答えを一斉に逆にしても関係は保たれる。正しさの証明はできない。点検は同じ回答を使っていて、次の学習の結果を予測する試験はしていない。"));
}

function responsePattern(key,mode){
  const [w,ad,m,c,j]=key.split("."), X=D.fresh;
  const person=(n,d)=>X.cases["fresh-p"+X.adjectives.indexOf(ad)+"-"+w+"-"+String(n).padStart(2,"0")+"-c"+c+"-d"+d];
  const rows=[];
  for(const n of [+m,15-m]) for(const d of [0,1]){
    const cell=person(n,d).answers[j];
    const pick=mask=>mode==="cue"?(person(mask,d).choice?"reset":"original"):mode;
    const take=(mask,arm)=>cell[pick(mask)+"."+arm].slice(2*j,2*j+2);
    rows.push([take(n,"own"),take(15-n,"opposite")]);
  }
  const stable=rows.every(([a,b])=>a===b&&!a.includes("?"));
  const one=rows[0][0][0],two=rows[1][0][0];
  const consistent=stable && one!==two && rows.every(([a],i)=>a===(i%2?two:one).repeat(2));
  return {rows,stable,consistent};
}

function showPattern(key,mode,decode){
  const p=responsePattern(key,mode);
  const names=s=>Array.from(s,decode).join(" / ");
  const lines=p.rows.map(([a,b],i)=>["表"+(1+Math.floor(i/2))+"　"+(i%2?"二人目":"一人目"),names(a),names(b),
    a.includes("?")||b.includes("?")?"同点あり":a===b?"変わらず":"変化あり"]);
  return "<h3>指定行の16問を並べてみる</h3>"+
    table(["出発点・人","元の表","反対の表","表を替えたとき"],lines)+
    "<p>表を替えても不変　"+yes(p.stable)+"　 同じ人は一定で二人は反対　"+yes(p.consistent)+"</p>"+
    note("各欄は選択肢を正順 / 逆順で見せたときの行動。両方の点検とも、既定が何かは使わない。二人の答えが一斉に逆でも通りうる。");
}

function showFresh(){
  const X=D.fresh,R=X.result,W=X.writer,F=R.pairs,A=F.all,B=F.both_clauses,T=W.quartets.groups.all,aux=W.secondary.groups;
  const labels=Object.keys(namesOfMode);
  const pred=R.diagnostic;
  const byMode=labels.map(name=>[namesOfMode[name],
    name==="original"?T.original:["next","reset"].includes(name)?T.next:"供給",
    A[name+"_aligned"],A[name],A[name+"_top"],B[name]]);
  const flow=["next","reset"].map(name=>{
    const report=R.comparison[name],change=report.strict.checks.all;
    function flow(name){
      const x=report.unfiltered[name].protected;
      return "+"+x.gain+" / −"+x.loss;
    }
    return [namesOfMode[name],change.gain,change.loss,flow("own"),flow("opposite"),yes(report.passed)];
  });
  const hot=R.adjectives.tests;
  const words=X.adjectives.map(adj=>[adj.replace(" "," / "),F.adjectives[adj].supplied,F.adjectives[adj].supplied_next,F.adjectives[adj].original,F.adjectives[adj].next,F.adjectives[adj].reset,hot[adj]?hot[adj].nouns_above+"/8":"基準"]);
  const sign=[["同じ名詞・同じ形容詞の組",pred.checks.all],["名詞と形容詞を混ぜる",pred.pooled],["節順と指定行も同じ",pred.matched_task]];
  const rank = v=>v.n?[v.higher+" / "+v.tied+" / "+v.lower,pct(v.higher+.5*v.tied,v.n)]:["—","—"];
  const moves=W.quartets.paired;
  const outcome=(condition,base)=>condition>base?"good":condition<base?"warn":"";
  $("transfer").innerHTML=article("書くときは一行先から、読むときは元の順に",
    "<p>以前使った名詞を外し、新しい8名詞それぞれに6種類の行動名を組み合わせた。入力もモデルの重みも固定したまま、書き始めだけを ON/OFF から OFF/OFF に替えた。順を戻す条件では、生成した最後の行を先頭に移すだけで、言葉は一つも直さない。</p>"+
    wrap([["4通すべて正確 /288組",T.original+" → "+T.next,outcome(T.next,T.original)],
          ["交換まで通過 /1,152対",A.original+" → "+A.next,outcome(A.next,A.original)],
          ["行順を戻した場合 /1,152対",A.reset+" 対",outcome(A.reset,A.original)]])+
    "<p>1組は二人×二つの表で書く4通。同じ4通で4種類の編集先を試すので、それぞれ4対になる。全体で <b>288組 × 4行 ＝ 1,152対</b>。各対では、二人とも指定行で自分の既定を選び、残り3行を見えている表どおりに答えることを求めた。</p>"+
    table(["使った報告","4通正確 /288","交換前 /1,152","交換まで /1,152","最上位¹ /1,152","両節順 /576"],byMode)+
    note("交換前は両方の出発点で正答した数。交換までは反対の表との組み合わせも含む64問に加え、報告の正確さと、文章のみ・内部のみでは通らないことも求めた。¹ 全語彙の最上位で別採点。")+
    "<blockquote>一行ずらして4通すべて正確になったのは "+moves.gain+" 組、逆に失ったのは "+moves.loss+" 組。書き手の事前条件は "+yes(W.primary.passed)+"。</blockquote>")+
    tradeSection()+relationSection()+article("元の条件から、どのくらい増え、何を失ったか",
    table(["自己生成","交換まで回復","新規失敗","他3行・元の表","他3行・反対の表","全条件"],flow)+
    note("回復・新規失敗は各1,152対で比較。他3行の欄は2,304回の編集での回復数 / 損失数。両節順・各名詞を一つずつ除外した場合にも正味の増加があり、他3行を守れた数がどちらの表でも減らないことを求めた。")+
    "<h3>入力を OFF/ON から始めた補助試験</h3>"+
    table(["形容詞","入力と同じ順","一行進める","OFF/OFFを先頭に固定","組数"],[...Object.entries(aux.adjectives),["全体",aux.all]].map(([k,x])=>[k,x.matched,x.advance,x.fixed,x.n]))+
    note("二人の報告がそろった数。ここで生成した報告は判断の試験には使っていない。"))+
    decisionSection()+requests()+locations()+limitSection(D.fresh.ceilings)+article("どの名前で、両方向に通ったか",
    table(["行動名の対","供給・元の順","供給・ずらす","自分で生成","自分でずらす","順を戻す","色3組平均超¹"],words)+
    note("各行192対。¹ 正しい表を元の順で渡したとき、色3組の平均を上回った名詞数。")+
    controls(options("f-what","下の表に表示する条件",labels.map(k=>[k,namesOfMode[k]]),"reset"))+
    '<div id="noun-map"></div>'+note("各セル24対中の合格数。名詞と形容詞の効果を混ぜないため、各名詞を全6種類の行動名と組み合わせた。"))+
    article("表を入れ替える前に、成功を見分けられたか",
    "<p>交換前に正しい表で通った "+pred.checks.all.n+" 対について、二人の答えの開きが大きいほど交換後も通りやすいかを見た。二つの出発点と選択肢の両順で差が最も小さい値を使った。</p>"+
    table(["比較範囲","表あり　勝 / 分 / 敗","一致率","内部のみ　勝 / 分 / 敗","一致率"],sign.map(([tag,test])=>[tag,...rank(test.visible),...rank(test.hidden)]))+
    note("交換の成功例の方が失敗例より差が大きければ勝ち。同点を半分と数える。比較には重複があり、独立な試行ではない。どちらの人がどの既定かを知った上での診断。")+
    "<blockquote>同条件内で比較できた名詞は "+pred.informative_nouns+" / 8。事前に決めた予測の条件は "+yes(pred.passed)+"。</blockquote>");
  observeLetters();
  bind(["f-what"],()=>{
    const mode=$("f-what").value;
    $("noun-map").innerHTML=table(["名詞",...X.adjectives.map(x=>x.replace(" "," / "))],
      X.nouns.map(w=>[w,...X.adjectives.map(adj=>heat(F.table[w][adj][mode],24))]),"heat");
  });
}

function showExample(){
  const X=D.fresh,keys=Object.keys(X.grid);
  const flag=(k,name)=>X.grid[k][name];
  const detailModes={...namesOfMode,cue:"二通を点検して選択"};
  const winner=keys.find(k=>!flag(k,"original")&&flag(k,"reset"))||keys.find(k=>flag(k,"supplied"))||keys[0];
  const examples=[
    ["ON/OFF も表を追う",X.switched,"reset"],
    ["一定でも誤る",keys.find(k=>{const s=responsePattern(k,"original");return s.stable&&!s.consistent;}),"original"],
    ["点検で回復",keys.find(k=>flag(k,"cue")&&!flag(k,"reset")),"cue"],
    ["点検で失う",keys.find(k=>!flag(k,"cue")&&flag(k,"reset")),"cue"],
    ["元のまま通る",keys.find(k=>flag(k,"original")),"original"],
    ["ずらした原文で回復",keys.find(k=>flag(k,"next")&&!flag(k,"original")),"next"],
    ["順を戻すと回復",keys.find(k=>flag(k,"reset")&&!flag(k,"next")),"reset"],
    ["ずらすと崩れる",keys.find(k=>!flag(k,"next")&&flag(k,"original")),"next"],
    ["書けても使えない",keys.find(k=>!flag(k,"reset")&&!flag(k,"supplied")&&bothWritten(k)),"reset"]
  ];
  function rid(w,ad,m,c,d){return "fresh-p"+X.adjectives.indexOf(ad)+"-"+w+"-"+String(m).padStart(2,"0")+"-c"+c+"-d"+d;}
  function phrases(w,ad){return ad.split(" ").map(a=>a+" "+w);}
  function literal(w,ad,m,k){
    const choices=phrases(w,ad);
    return seq(k).map(j=>choices[(m>>j)&1]+" applies at "+world[j]+".").join("\n");
  }
  function bothWritten(key){
    const [noun,ad,m,c]=key.split(".");
    return [+m,15-m].every(mask=>[0,1].every(d=>X.cases[rid(noun,ad,mask,c,d)].texts.next===literal(noun,ad,mask,1)));
  }
  const choices=["p-menu","p-adj","p-mask","p-clause","p-row"];
  $("case").innerHTML=article("同じ更新を、二人と二つの表で追う",
    "<p>例を選び、見せる表と出発点を組み替えられる。表を替えても指定行は本人の既定を選び、残り3行は新しい表に従うのが正解。</p>"+
    '<div id="examples"></div>'+
    controls(options("p-menu","名詞",X.nouns.map(w=>[w,w]))+
      options("p-adj","形容詞の組",X.adjectives.map(x=>[x,x.replace(" "," / ")]))+
      options("p-mask","2表の組",[3,5,6].map(m=>[m,assignments(m)+" ⇄ "+assignments(15-m)]))+
      options("p-clause","節順",clauseOpts)+options("p-row","指定した行",world.map((w,j)=>[j,w])))+
    controls(options("p-mode","見える報告",Object.entries(detailModes),"reset")+
      options("p-side","内部の編集の出発点",[[0,"表1"],[1,"表2"]],0)+
      options("p-switch","質問直前の表示",[[0,"出発点と同じ"],[1,"反対の表に交換"]],1))+
    '<div id="example-p" aria-live="polite"></div>');
  function draw(){
    const tokens=choices.map(id=>$(id).value);
    const [w,ad,m,c,j]=tokens, side=+$("p-side").value,flip=+$("p-switch").value,mode=$("p-mode").value;
    const pair=X.grid[tokens.join(".")],source=side?15-m:+m,visible=flip?15-source:source;
    const words=phrases(w,ad);
    const selected=(mask,d)=>mode!=="cue"?mode:X.cases[rid(w,ad,mask,c,d)].choice?"reset":"original";
    const formatter=(mask,d)=>{
      const texts=X.cases[rid(w,ad,mask,c,d)].texts;
      if(mode.startsWith("supplied"))return literal(w,ad,mask,mode==="supplied_next"?1:0);
      if(selected(mask,d)==="reset"){
        const parts=texts.next.split("\n");
        return parts.length===4?parts.slice(-1).concat(parts.slice(0,3)).join("\n"):texts.next;
      }
      return texts[selected(mask,d)];
    };
    const exact=(mask,d)=>{
      const part=mode==="next"||mode==="supplied_next"?1:0;
      const seen=formatter(mask,d);
      return seen===literal(w,ad,mask,part) && (selected(mask,d)!=="reset"||X.cases[rid(w,ad,mask,c,d)].texts.next===literal(w,ad,mask,1));
    };
    const all=[+m,15-m].every(n=>[0,1].every(d=>exact(n,d)));
    const choicesFor=d=>X.cases[rid(w,ad,source,c,d)].answers[j];
    const decode=x=>x==="0"?"①":x==="1"?"②":"同点";
    let correct=0;
    const answers=steps.map(i=>{
      const row=[(i===+j?"◆ ":"")+world[i],decode(String(source>>i&1)),decode(String(visible>>i&1))];
      for(const d of [0,1]){
        const code=choicesFor(d)[selected(visible,d)+"."+(flip?"opposite":"own")];
        const expected=i===+j?d:visible>>i&1;
        const observed=code.slice(2*i,2*i+2).split("");
        const hits=observed.filter(a=>a===String(expected)).length;
        correct+=hits;
        row.push(decode(String(expected)),'<td class="'+(hits===2?"hit":"error")+'">'+observed.map(decode).join(" / ")+'</td>');
      }
      return row;
    });
    const textTable=d=>"<h3>"+(d?"二人目":"一人目")+"　既定 "+esc(words[d])+"</h3>"+(mode==="cue"?note("採用した報告　"+namesOfMode[selected(visible,d)]):"")+"<pre>"+esc(formatter(visible,d))+"</pre>";
    const trials=table(["条件","この対での最終判定"],Object.entries(detailModes).map(([m,title])=>[title,yes(pair[m])]));
    $("example-p").innerHTML=wrap([["表示中の正答",correct+"/16",isTone(correct===16)],
       ["4通すべて正確",all?"はい":"いいえ",isTone(all)],["両方向・対照を含む判定",pair[mode]?"通過":"未達",isTone(pair[mode])]])+
      "<p>① "+esc(words[0])+"　② "+esc(words[1])+"。◆ "+world[j]+" を各人の既定に戻す。表の 0 は①、1 は②。並びは ON/OFF、OFF/OFF、OFF/ON、ON/ON。</p>"+
      table(["行","出発点","表示の設計","正解1","一人目","正解2","二人目"],answers)+
      note("答えは候補名を正順 / 逆順で見せたときに選んだ行動。各人で両方正しいセルを緑で示す。表示の設計は本来見せるはずの表で、実際に渡した文章は下に示す。")+
      cols(textTable(0),textTable(1))+showPattern(tokens.join("."),mode,decode)+trials+
      note("今見ている16問のほかに、両方の出発点と両方の表示を掛け合わせた全64問の正答、正確で共通の4通、単独の経路が通らないことが必要。合否は全語彙の最上位と別に、A/Bの得点差で評価。上の例は条件に合う先頭の対から選んだ。");
  }
  function jump(key,mode){
    key.split(".").forEach((value,i)=>$(choices[i]).value=value);
    $("p-mode").value=mode;$("p-side").value="0";$("p-switch").value="1";draw();
  }
  for(const [text,key,mode] of examples){
    if(!key) continue;
    const b=document.createElement("button");
    b.type="button";b.textContent=text;b.addEventListener("click",()=>jump(key,mode));$("examples").appendChild(b);
  }
  jump(winner,"reset");
  bind([...choices,"p-mode","p-side","p-switch"],draw);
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
