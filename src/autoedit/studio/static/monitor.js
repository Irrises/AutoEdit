export const el = id => document.getElementById(id);
export const states = {
  queued:"已排队", running:"进行中", complete:"已交付", failed:"执行失败",
  needs_review:"需要复核", interrupted:"已中断"
};
export const modes = Object.fromEntries(Array.from(el("operation").options, o => [o.value, o.text]));
const stages = [
  ["素材预处理", "preprocess"], ["视觉理解", "understand"], ["叙事规划", "director", "retrieval"],
  ["剪辑决策", "editor", "commit"], ["视频执行", "render_preview", "render"], ["质量检查", "reviewer", "deliver"]
];
export function node(tag, text = "", className = "") {
  const item = document.createElement(tag);
  item.textContent = text;
  item.className = className;
  return item;
}
export function clock(seconds) {
  const ticks = Number.isFinite(seconds) ? Math.max(0, Math.floor(seconds * 100 + .0001)) : 0;
  const pad = value => String(value).padStart(2, "0");
  return pad(Math.floor(ticks / 6000)) + ":" + pad(Math.floor(ticks / 100) % 60) + "." + pad(ticks % 100);
}
const player = el("player");
let media = null;
let objectURL = null;
let output = null;
let source = null;
let segments = [];
function highlight() {
  el("clock").textContent = clock(player.currentTime);
  const index = media === output && output ? segments.findIndex(
    s => player.currentTime >= s.output[0] && player.currentTime < s.output[1]) : -1;
  for (const id of ["track","cuts"]) {
    Array.from(el(id).children).forEach((item, i) => item.classList.toggle("selected", index === i));
  }
}
function show(item, time = 0) {
  const isResult = item && item === output;
  el("input-tab").setAttribute("aria-pressed", String(!isResult));
  el("output-tab").setAttribute("aria-pressed", String(Boolean(isResult)));
  el("draft").hidden = !(isResult && item.draft);
  if (item !== media) {
    media = item;
    player.pause();
    player.removeAttribute("src");
    if (objectURL) URL.revokeObjectURL(objectURL);
    objectURL = item?.file ? URL.createObjectURL(item.file) : null;
    if (item) player.src = objectURL || item.url || "/api/source?ref=" + encodeURIComponent(item.ref);
    player.hidden = Boolean(!item);
    el("empty").hidden = Boolean(item);
    el("view-label").textContent = item?.name || "未选择素材";
    el("spec").textContent = el("playback-error").textContent = "";
    el("length").textContent = clock(0);
    player.load();
  }
  if (item) player.currentTime = time;
  highlight();
}
player.ontimeupdate = highlight;
player.onloadedmetadata = () => {
  el("spec").textContent = player.videoWidth + " × " + player.videoHeight;
  el("length").textContent = clock(player.duration);
};
player.onerror = () => {
  if (media && player.hasAttribute("src"))
    el("playback-error").textContent = "此视频无法播放，请检查文件是否可读及浏览器对编码格式的支持。";
};
export function preview(item) {
  source = item || null;
  el("input-tab").disabled = !source;
  show(source || output);
}
el("input-tab").onclick = () => show(source);
el("output-tab").onclick = () => show(output);
function seek(time) {
  if (!output) return;
  show(output, time);
  if (player.getBoundingClientRect().bottom < 100)
    player.scrollIntoView({behavior:"smooth", block:"center"});
}
function timeline(job) {
  segments = job.segments || [];
  el("timeline").hidden = !segments.length;
  el("track").replaceChildren();
  el("cuts").replaceChildren();
  el("cut-count").textContent = "V" + job.version + " · " + segments.length + " 个镜头";
  segments.forEach((segment, i) => {
    const [start, end] = segment.output;
    const mark = node("button", i + 1);
    mark.style.flex = String(end - start) + " 1 0";
    mark.title = "镜头 " + (i + 1) + " · " + segment.source_file + " · " + clock(start);
    mark.setAttribute("aria-label", mark.title);
    const cut = node("button");
    cut.append(node("time", clock(start)), node("span", segment.source_file, "cut-name"),
      node("small", "原片 " + segment.source_range.map(clock).join(" – ")));
    mark.onclick = cut.onclick = () => seek(start);
    el("track").append(mark);
    el("cuts").append(cut);
  });
  el("review").hidden = !job.summary && !job.issues?.length;
  el("coverage").textContent = job.operation === "remove_freezes" ?
    "清理 " + job.glitches + " 处" : "抽查 " + job.sample_count + " 帧";
  el("summary").textContent = job.operation === "remove_freezes" && job.summary
    ? "已核对原片保留顺序、删除区间和编码帧数。请确认是否保留了有意设计的静止画面。"
    : job.summary || "";
  el("issues").replaceChildren();
  for (const issue of job.issues || []) {
    const button = node("button");
    const label = {blocking:"需修改",warning:"提醒",info:"说明"}[issue.severity];
    button.append(node("time",clock(issue.time)),node("span",label + " · " + issue.description + " " + issue.action));
    button.onclick = () => seek(issue.time);
    el("issues").append(button);
  }
}
export function setState(status, detail) {
  el("state").textContent = states[status] || status;
  el("state").dataset.status = status;
  el("detail").textContent = detail;
}
export function display(job = {}) {
  const {status, operation, stage, video, preview: draft} = job;
  const applicable = stages.filter((_, i) => {
    if (operation === "remove_freezes") return i !== 1 && i !== 2;
    return i !== 2 || !["assemble_storyboard","order_sources"].includes(operation);
  });
  const index = applicable.findIndex(s => s.includes(stage));
  el("stages").replaceChildren(...applicable.map(([label], i) => {
    const phase = i < index || status === "complete" ? "passed" : i === index ? "current" : "";
    return node("li", label, phase);
  }));
  const detail = {
    queued:"任务已进入队列，工作台会按提交顺序处理。",
    running:"正在处理" + (index >= 0 ? " · " + applicable[index][0] : "") + "，可稍后从最近任务查看。",
    complete:"成片已通过检查，可播放或下载。",
    needs_review:"任务需要人工复核，尚未交付成片。"
  };
  setState(status || "等待提交", job.detail || detail[status] || "提交任务后，这里会显示当前阶段和处理结果。");
  el("job-meta").hidden = !job.id;
  el("stats").textContent = [modes[operation], job.id?.slice(0, 8), "模型调用 " + (job.model_calls || 0) + " 次"].filter(Boolean).join(" · ");
  el("reuse").hidden = !job.sources?.length;
  el("output-tab").disabled = !(video || draft);
  el("output-tab").textContent = draft ? "待复核预览" : "成片预览";
  el("download").hidden = !video;
  if (video) el("download").href = video;
  else el("download").removeAttribute("href");
  timeline(job);
  if (video || draft) {
    output = {url:video || draft, draft:!!draft, name:job.title || "V" + job.version};
    show(output);
  } else if (output) {
    output = null;
    show(source);
  }
}
preview(null);
display();
