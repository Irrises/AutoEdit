import {display, el, modes, node, preview, setState, states} from "./monitor.js";

const hints = {
  auto:"根据剪辑要求选择处理方式。",
  free_edit:"允许挑选、裁短和重新组合素材。",
  order_sources:"按内容排序，完整使用每份素材一次。",
  assemble_storyboard:"按分镜顺序，每个分镜使用一份不同的完整素材。",
  remove_freezes:"只处理一份视频，保留原帧率。此功能无需模型。"
};
const sources = [];
const headers = {"X-AutoEdit-Studio":"1"};
let workspace, selected, job, timer, generation = 0, submitting = false;
const drawer = el("drawer");
const content = el("drawer-content");
const error = message => { el("errors").textContent = message; };

async function api(path, options) {
  const response = await fetch(path, {cache:"no-store", ...options});
  if (!response.ok) {
    let detail = "请求失败 (" + response.status + ")";
    try { detail = (await response.json()).detail || detail; } catch {}
    const problem = new Error(detail);
    problem.status = response.status;
    throw problem;
  }
  return response.json();
}
function settings() {
  const operation = el("operation").value;
  el("hint").textContent = hints[operation];
  el("storyboard-row").hidden = operation !== "assemble_storyboard";
  el("slots").required = !el("storyboard-row").hidden;
  el("duration-label").textContent = el("target").value ? el("target").value + " 秒" : "默认";
  el("configuration").hidden = !workspace?.model_error || operation === "remove_freezes";
  el("configuration").textContent = "模型配置不完整，点击顶部查看。清理重复帧可离线使用。";
}
el("operation").onchange = el("target").oninput = settings;
function refresh() {
  el("count").textContent = sources.length + " / 20";
  el("fields").disabled = submitting;
  el("submit").disabled = !workspace || submitting;
  el("new").disabled = el("reuse").disabled = el("history").disabled = submitting;
  el("submit").querySelector("span").textContent = submitting ? "正在提交…" : "开始剪辑";
  el("sources").replaceChildren();
  for (const item of sources) {
    const row = node("li", "", selected === item ? "active" : "");
    const name = node("button", "", "source");
    const remove = node("button", "×", "remove");
    name.type = remove.type = "button";
    name.title = item.name;
    name.innerHTML = '<svg aria-hidden="true"><use href="#film-icon"/></svg>';
    name.append(node("span", item.name));
    name.onclick = () => {
      selected = item;
      preview(item);
      for (const child of el("sources").children) child.classList.toggle("active", child === row);
    };
    remove.setAttribute("aria-label", "移除 " + item.name);
    remove.onclick = () => {
      sources.splice(sources.indexOf(item), 1);
      if (selected === item) {
        selected = sources[0];
        preview(selected);
      }
      refresh();
    };
    row.append(name, remove);
    el("sources").append(row);
  }
  settings();
}
function add(items) {
  if (submitting) return;
  error("");
  for (const item of items) {
    if (sources.length >= 20) { error("每次最多选择 20 个视频。"); break; }
    if (item.file && (!item.file.size || item.file.size > 2 * 1024 ** 3)) {
      error("单个文件不能为空或超过 2 GiB。"); continue;
    }
    if (!/\.(mp4|mov|mkv|webm|m4v|avi|ts|mts)$/i.test(item.name)) {
      error("请选择支持的视频文件。"); continue;
    }
    if (sources.some(s => s.key === item.key)) continue;
    sources.push(item);
    if (sources.length === 1) {
      selected = item;
      preview(item);
    }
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
function readBrief() {
  const operation = el("operation").value;
  const brief = {theme:el("brief").value.trim(), operation, audio_policy:el("mute").checked ? "mute" : "original"};
  if (!sources.length || !brief.theme) throw new Error("请选择素材并描述剪辑要求。");
  if (operation === "remove_freezes" && sources.length !== 1)
    throw new Error("清理重复帧需要且仅需要一份素材。");
  if (operation === "assemble_storyboard") {
    brief.storyboard = el("slots").value.split("\n").map(s => s.trim()).filter(Boolean);
    if (!brief.storyboard.length || brief.storyboard.length > sources.length)
      throw new Error("请逐行填写分镜，每个分镜至少需要一份不同的素材。");
  }
  const target = el("target").value, min = el("minimum").value, max = el("maximum").value;
  if (target) {
    brief.target_seconds = Number(target);
    brief.min_seconds = Number(min || target);
    brief.max_seconds = Number(max || target);
    if (brief.min_seconds > brief.target_seconds || brief.max_seconds < brief.target_seconds)
      throw new Error("目标时长须在最短和最长之间。");
  } else if (min || max) throw new Error("设置时长范围时，请同时填写目标时长。");
  if (workspace.model_error && !["auto","remove_freezes"].includes(operation))
    throw new Error("该剪辑方式需要模型，请先完成服务器配置。");
  return brief;
}
function stopWatching() {
  generation++;
  clearTimeout(timer);
  job = null;
  display();
  try { localStorage.removeItem("autoedit.job"); } catch {}
}
function watch(id) {
  if (!/^[a-f0-9-]{36}$/.test(id)) return;
  stopWatching();
  const token = generation;
  try { localStorage.setItem("autoedit.job", id); } catch {}
  async function poll() {
    try {
      const result = await api("/api/jobs/" + id);
      if (token !== generation) return;
      job = result;
      display(job);
      if (["queued","running"].includes(job.status)) timer = setTimeout(poll, 2000);
    } catch (err) {
      if (token !== generation) return;
      if (err.status === 404) stopWatching();
      else timer = setTimeout(poll, 8000);
      setState("无法读取进度", err.message);
    }
  }
  poll();
}
function compose(previous) {
  stopWatching();
  el("edit").reset();
  el("timing").open = false;
  sources.length = 0;
  selected = null;
  preview(null);
  error("");
  if (previous) {
    const brief = previous.brief;
    el("brief").value = brief.theme;
    el("operation").value = brief.operation || "auto";
    el("slots").value = (brief.storyboard || []).join("\n");
    el("mute").checked = brief.audio_policy === "mute";
    for (const [id,key] of [["target","target_seconds"],["minimum","min_seconds"],["maximum","max_seconds"]])
      el(id).value = brief[key] ?? "";
    el("timing").open = Boolean(brief.target_seconds);
    add(previous.sources.map(s => ({...s, key:s.ref})));
  }
  refresh();
  el("brief").focus();
}
el("new").onclick = () => compose(null);
el("reuse").onclick = () => compose(job);
el("edit").onsubmit = async event => {
  event.preventDefault();
  if (submitting || !workspace) return;
  let brief;
  try { brief = readBrief(); } catch (err) { error(err.message); return; }
  error("");
  stopWatching();
  submitting = true;
  refresh();
  try {
    for (const [index, item] of sources.entries()) {
      if (item.ref) continue;
      setState("正在上传", (index + 1) + " / " + sources.length + " · " + item.name);
      const saved = await api("/api/uploads?name=" + encodeURIComponent(item.name),
        {method:"POST", headers, body:item.file});
      item.ref = saved.source;
    }
    const created = await api("/api/jobs", {
      method:"POST", headers:{...headers,"Content-Type":"application/json"},
      body:JSON.stringify({brief, sources:sources.map(s => s.ref)})
    });
    watch(created.id);
  } catch (err) {
    setState("提交失败", err.message);
    error(err.message);
  } finally {
    submitting = false;
    refresh();
  }
};
function openDrawer(title) {
  el("dialog-title").textContent = title;
  content.replaceChildren();
  drawer.showModal();
}
el("close").onclick = () => drawer.close();
el("model").onclick = () => {
  openDrawer("模型配置");
  if (!workspace) { content.append(node("p","未连接到工作台。请刷新页面。")); return; }
  if (workspace.model_error) {
    const key = workspace.profile === "local" ? "AUTOEDIT_LOCAL_BASE_URL、AUTOEDIT_LOCAL_SERVED_MODEL" :
      "AUTOEDIT_API_BASE_URL、AUTOEDIT_API_PROTOCOL、AUTOEDIT_API_MODEL、AUTOEDIT_API_KEY";
    content.append(node("p", workspace.model_error + "\n\n请在服务器的 .env 中配置 " + key +
      " 后重启工作台。混合模式还需配置本地服务。"));
  } else {
    const labels = {library:"素材建库", director:"导演", retrieval:"素材检索", retrieval_observe:"候选复查", editor:"剪辑师", reviewer:"审片人"};
    for (const [key, route] of Object.entries(workspace.models)) {
      const row = node("div","","model-row");
      row.append(node("span",labels[key]),node("b",route.model + " · " + route.provider));
      content.append(row);
    }
    content.append(node("p","这里显示服务器加载的模型配置，未向模型发起连接测试。"));
  }
};
el("history").onclick = async () => {
  openDrawer("最近任务");
  content.append(node("p","正在读取…"));
  try {
    const data = await api("/api/jobs");
    if (!drawer.open || el("dialog-title").textContent !== "最近任务") return;
    content.replaceChildren();
    if (!data.jobs.length) content.append(node("p","还没有任务。提交后可在这里重新查看。"));
    for (const item of data.jobs) {
      const button = node("button","","history-item");
      const label = node("div",item.title || item.id);
      label.append(node("small",modes[item.operation] + " · " + new Date(item.created * 1000).toLocaleString("zh-CN")));
      const badge = node("span",states[item.status] || item.status,"status");
      badge.dataset.status = item.status;
      button.append(label,badge);
      button.onclick = () => { drawer.close(); watch(item.id); };
      content.append(button);
    }
  } catch (err) { content.replaceChildren(node("p", err.message)); }
};
async function init() {
  try {
    workspace = await api("/api/workspace");
    const label = {local:"本地", api:"API", hybrid:"混合"}[workspace.profile];
    el("profile").textContent = label + (workspace.model_error ? " · 待配置" : " · 已配置");
    el("model").classList.toggle("ready", !workspace.model_error);
    for (const name of workspace.library) el("library").add(new Option(name, name));
    el("server-row").hidden = !workspace.library.length;
  } catch (err) { error(err.message); el("profile").textContent = "连接失败"; }
  refresh();
  try { const previous = localStorage.getItem("autoedit.job"); if (previous) watch(previous); } catch {}
}
init();
