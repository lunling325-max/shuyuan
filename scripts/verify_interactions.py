"""本机 UI 回归。真实库与图谱接口，译文、模型复核结果使用确定性前端夹具。"""

import io
import os
from contextlib import redirect_stdout
from pathlib import Path

import shoot
from ui_smoke import find_browser, start_local_server

ROOT = Path(__file__).resolve().parents[1]
SETUP = r"""
(async () => {
  const $ = q => document.querySelector(q);
  const wait = ms => new Promise(r => setTimeout(r, ms));
  const until = async (fn, name) => {
    for (let n=0; n<600; ++n) {
      if (fn()) return;
      await wait(50);
    }
    throw new Error(name);
  };
  const goto = name => $('#nav [data-v="'+name+'"]').click();
  await until(() => $('#rows tr') && $('#paper-pick').value, 'library');
"""
GRAPH = SETUP + r"""
  goto('graph');
  await until(() => $('#graph-bars .bar-row'), 'rank');
  const n = document.querySelectorAll('#graph-bars .bar-row').length;
  $('[data-metric=betweenness]').click();
  const m = document.querySelectorAll('#graph-bars .bar-row').length;
  if (!(m > 0 && m < n)) throw new Error('bridge rank count: '+m);
  $('#graph-bars .bar-row').click();
  const first = $('.gnode.sel').dataset.id;
  if (!$('#graph-canvas line.active')) throw new Error('no highlight');
  $('#graph-detail .path-link').click();
  if ($('.gnode.sel').dataset.id === first) throw new Error('edge navigation');
  $('#graph-detail button.btn').click();
  if ($('.gnode.sel') || $('.gnode.quiet')) throw new Error('reset');
  $('#graph-bars .bar-row').click();
  return 'PASS graph '+n+' papers, '+m+' bridges';
})()
"""
READ = SETUP + r"""
  const realFetch = window.fetch.bind(window);
  const paragraphs = Array.from({length:18}, (_,i) => ({
    en: 'Section '+i+'. '+('Measured values depend on the input data. ').repeat(i%2 ? 2 : 8),
    zh: '第'+i+'段。'+('测量结果依赖输入数据。').repeat(i%2 ? 10 : 3)
  }));
  // 取一篇确有第 2 块的论文。库中可能排在首位的是只有一块的测试页。
  const papers = await (await realFetch('/api/papers')).json();
  const paper = papers.find(p=>p.chunks>2).id;
  if ($('#paper-pick').value!==paper) {
    $('#paper-pick').value=paper;
    $('#paper-pick').dispatchEvent(new Event('change'));
    await until(()=>location.hash.endsWith(paper) || $('#qa-body').textContent.includes(papers.find(p=>p.id===paper).title), 'load real paper');
  }
  let token = 0;
  window.fetch = async (url, opt) => {
    if (url.endsWith('/chunks')) return Response.json([0,1].map(index => ({
      index, text: paragraphs.map(p=>p.en).join('\n\n'), section:'Test '+index,
      page_start:1, page_end:1
    })));
    if (url.includes('/bilingual?chunk=')) {
      const t = ++token;
      await wait(t===1 ? 400 : 20);
      return Response.json({paragraphs,model:'fixture-'+t,page_start:1,chunk:t-1});
    }
    return realFetch(url,opt);
  };
  goto('compare');
  await until(() => token>0, 'first translation');
  const picker = $('#cmp-chunk');
  picker.value='1';
  picker.dispatchEvent(new Event('change'));
  await wait(600);
  if ($('#cmp-model').textContent !== 'fixture-2') throw new Error('stale translation');
  const [l,r] = document.querySelectorAll('#view-compare .pane');
  const row = $('#cmp-en [data-pair="3"]');
  row.dispatchEvent(new PointerEvent('pointerover',{bubbles:true}));
  if (!$('#cmp-zh [data-pair="3"].paired')) throw new Error('pair hover');
  const bar = $('#cmp-divider');
  if (innerWidth > 1023) {
    bar.dispatchEvent(new KeyboardEvent('keydown', {key:'ArrowRight'}));
    if (bar.getAttribute('aria-valuenow')!=='55') throw new Error('divider');
    bar.dispatchEvent(new MouseEvent('dblclick'));
  }
  l.scrollTop=240;
  await until(()=>r.scrollTop>0, 'left to right');
  r.scrollTop=r.scrollHeight;
  await until(()=>l.scrollTop+l.clientHeight>=l.scrollHeight-2, 'right to left');
  $('#cmp-sync').click();
  const bottom=l.scrollTop;
  r.scrollTop=0;
  await wait(130);
  if (l.scrollTop !== bottom) throw new Error('sync off');
  $('#cmp-sync').click();
  window.fetch=realFetch;
  $('#cmp-source').click();
  await until(()=>$('#nav [data-v=reader]').getAttribute('aria-selected')==='true', 'reader');
  if ($('#paper-pick').value!==paper) throw new Error('wrong paper');
  return 'PASS paired scroll, race, highlight, jump';
})()
"""
QA = SETUP + r"""
  goto('reader');
  const realFetch = window.fetch.bind(window);
  const reasons = ['语义复核通过','引文不足以支持全部结论','语义复核未完成，仅核验原文'];
  let count=0;
  window.fetch = async (url, opt) => {
    if (!url.endsWith('/qa/stream')) return realFetch(url,opt);
    if (!JSON.parse(opt.body).review_support) throw new Error('review option');
    const i=count++;
    const item={text:'演示结论', reason:'逐字命中；'+reasons[i], status:i===1?'weak':'supported',anchors:[]};
    const frames = [['meta',{}],['queries',{queries:['demo']}],['evidence',{hits:[]}],
      ['review',{count:1}],['claims',{claims:[item],stats:{weak:i===1?1:0,supported:i===1?0:1}}],
      ['done',{took_ms:10}]];
    return new Response(frames.map(([k,v])=>'event: '+k+'\ndata: '+JSON.stringify(v)+'\n\n').join(''),
      {headers:{'Content-Type':'text/event-stream'}});
  };
  $('#qa-review').click();
  for (const reason of reasons) {
    $('#qa-input').value='测试语义复核';
    $('#qa-send').click();
    await until(()=>$('#qa-body').textContent.includes(reason), reason);
  }
  goto('agent');
  $('#ag-task').value='找桥梁论文和原文依据';
  $('#ag-run').click();
  await until(()=>$('#ag-state').textContent.startsWith('完成'), 'offline agent');
  if (!$('#ag-plan-out').textContent.includes('图谱与版本分析')) throw new Error('route missing');
  if (!$('#ag-trace').textContent.includes('find_main_papers') ||
      !$('#ag-answer').textContent.includes('中介中心性')) throw new Error('missing graph result');
  const rows = document.querySelectorAll('#ag-answer .ag-ranking [data-paper]');
  if (rows.length !== 3) throw new Error('expected top three real rankings');
  const last = rows[2];
  const expected = last.getAttribute('data-paper');
  last.click();
  await until(() => $('#paper-pick').value === expected && $('#paper-pick').offsetWidth, 'open third paper');
  goto('agent');
  return 'PASS three review states, offline graph execution, three ranks, reader jump';
})()
"""


def main():
    os.environ.update(DEEPSEEK_API_KEY="", PAPER_TRACKING_SCHEDULER="0")
    shoot.CHROME = find_browser() or shoot.CHROME
    base, stop = start_local_server(ROOT / "data/papers", timeout=120.0)
    try:
        for label, js, width in [
            ("graph", GRAPH, 1440), ("read", READ, 1440),
            ("mobile", READ, 390), ("qa", QA, 1440),
        ]:
            buf = io.StringIO()
            with redirect_stdout(buf):
                shoot.shoot(base, ROOT / "build" / f"check-{label}.png",
                            width, 860, False, js, 150)
            print(buf.getvalue(), flush=True)
            if "eval → PASS" not in buf.getvalue():
                raise RuntimeError(label)
    finally:
        stop()


if __name__ == "__main__":
    main()
