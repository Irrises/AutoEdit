"use strict";
const el = id => document.getElementById(id);
const sources = [];
const stageNames = {preprocess:"登记素材", understand:"理解画面与建库", director:"规划段落", retrieval:"复查候选镜头", editor:"选择镜头与切点", commit:"提交时间线", render_preview:"渲染预览", reviewer:"审查成片", deliver:"交付"};
const stateNames = {queued:"已排队", running:"进行中", complete:"已交付", failed:"执行失败", needs_review:"需要复核", interrupted:"已中断"};
let modelReady = false, busy = false, objectURL = null, currentJob = null;
let timer = null;
async function api(path, options) {
  const response = await fetch(path, options);
  if (!response.ok) {
    let detail = "请求失败 (" + response.status + ")";
    try { detail = (await response.json()).detail || detail; } catch {}
    throw new Error(detail);
  }
  return response.json();
}
function player(url, label) {
  const node = el("player");
  node.pause();
  node.removeAttribute("src");
  if (objectURL) URL.revokeObjectURL(objectURL);
  objectURL = url instanceof File ? URL.createObjectURL(url) : null;
  if (url) node.src = objectURL || url;
  node.load();
  node.hidden = !url;
  el("empty").hidden = Boolean(url);
  el("view-label").textContent = label;
}
function preview(item) {
  player(item.file || "/api/source?ref=" + encodeURIComponent(item.ref), item.name);
}
function refresh() {
  el("sources").replaceChildren();
  for (const item of sources) {
    const row = document.createElement("li"), name = document.createElement("button"), remove = document.createElement("button");
    name.type = remove.type = "button";
    name.className = "source";
    name.textContent = item.name;
    name.onclick = () => preview(item);
    remove.className = "remove";
    remove.textContent = "×";
    remove.setAttribute("aria-label", "移除 " + item.name);
    remove.disabled = busy;
    remove.onclick = () => {
      sources.splice(sources.indexOf(item), 1);
      if (el("view-label").textContent === item.name) {
        if (sources.length) preview(sources[0]); else player(null, "等待素材");
      }
      refresh();
    };
    row.append(name, remove);
    el("sources").append(row);
  }
  el("submit").disabled = busy || !modelReady;
  el("files").disabled = el("library").disabled = busy;
}
function add(items) {
  if (busy) return;
  el("errors").textContent = "";
  for (const item of items) {
    if (sources.length >= 20) { el("errors").textContent = "每次最多选择 20 个视频。"; break; }
    if (item.file && item.file.size > 2 * 1024 ** 3) { el("errors").textContent = "单个上传文件上限为 2 GiB。"; continue; }
    if (sources.some(x => x.key === item.key)) continue;
    sources.push(item);
    if (sources.length === 1) preview(item);
  }
  refresh();
}
function addFiles(files) {
  add(Array.from(files, file => ({name:file.name, key:[file.name,file.size,file.lastModified].join("/"), file})));
}
el("files").onchange = event => { addFiles(event.target.files); event.target.value = ""; };
el("library").onchange = event => {
  const name = event.target.value;
  if (name) add([{name, key:"library:" + name, ref:"library:" + name}]);
  event.target.value = "";
};
for (const type of ["dragover","dragleave","drop"]) el("drop").addEventListener(type, event => {
  event.preventDefault();
  el("drop").classList.toggle("over", type === "dragover");
  if (type === "drop") addFiles(event.dataTransfer.files);
});
function track(id) {
  clearTimeout(timer);
  currentJob = id;
  localStorage.setItem("autoedit.job", id);
  busy = true;
  refresh();
  async function poll() {
    try {
      const job = await api("/api/jobs/" + id);
      if (id !== currentJob) return;
      const stage = stageNames[job.stage];
      el("state").textContent = stateNames[job.status] || job.status;
      el("detail").textContent = [stage, job.detail, "任务 " + id].filter(Boolean).join("\n");
      const index = Object.keys(stageNames).indexOf(job.stage);
      el("progress").style.width = (job.status === "complete" ? 100 : 100 * (index + 1) / 10) + "%";
      if (job.video) {
        player(job.video, "成片");
        el("download").href = job.video;
        el("download").hidden = false;
      }
      if (["queued","running"].includes(job.status)) {
        timer = setTimeout(poll, 1800);
      } else { busy = false; refresh(); }
    } catch (err) {
      el("state").textContent = "无法读取进度";
      el("detail").textContent = err.message;
      busy = false;
      refresh();
      timer = setTimeout(poll, 8000);
    }
  }
  poll();
}
el("edit").onsubmit = async event => {
  event.preventDefault();
  if (busy) return;
  el("errors").textContent = "";
  const target = Number(el("target").value);
  const brief = {theme:el("brief").value.trim(), target_seconds:target, min_seconds:Number(el("minimum").value || target), max_seconds:Number(el("maximum").value || target), audio_policy:el("mute").checked ? "mute" : "original"};
  if (!sources.length || !brief.theme || brief.min_seconds > target || brief.max_seconds < target) {
    el("errors").textContent = "请选择素材并描述剪辑要求，目标时长须在最短和最长之间。"; return;
  }
  busy = true; refresh();
  clearTimeout(timer); currentJob = null; localStorage.removeItem("autoedit.job");
  el("download").hidden = true; el("progress").style.width = "0";
  try {
    const headers = {"X-AutoEdit-Studio":"1"};
    for (const [i, item] of sources.entries()) {
      if (!item.ref) {
        el("state").textContent = "正在上传";
        el("detail").textContent = (i + 1) + " / " + sources.length + " · " + item.name;
        const result = await api("/api/uploads?name=" + encodeURIComponent(item.name), {method:"POST", headers, body:item.file});
        item.ref = result.source;
      }
    }
    const job = await api("/api/jobs", {method:"POST", headers:{...headers,"Content-Type":"application/json"}, body:JSON.stringify({brief, sources:sources.map(x => x.ref)})});
    track(job.id);
  } catch (err) {
    el("state").textContent = "提交失败"; el("detail").textContent = err.message;
    busy = false; refresh();
  }
};
async function initialize() {
  try {
    const data = await api("/api/workspace");
    el("profile").textContent = "模型配置 · " + data.profile;
    modelReady = !data.model_error;
    if (!modelReady) {
      el("configuration").textContent = "模型配置需要补全，填写工作区 .env 后重启服务。 " + data.model_error;
      el("configuration").hidden = false;
    }
    for (const name of data.library) el("library").add(new Option(name, name));
    el("server-row").hidden = !data.library.length;
  } catch (err) { el("errors").textContent = err.message; }
  refresh();
  const previous = localStorage.getItem("autoedit.job");
  if (previous) track(previous);
}
el("submit").disabled = true;
initialize();
