"""Static and linked views of the archived slot transport."""

import json

import matplotlib.pyplot as plt
import numpy as np


def _centered(values, axis=-2):
    return np.diff(values, axis=axis).squeeze(axis) / 2


def _stage_rows(archive):
    labels = archive["transport_stage_name"]
    select = np.asarray(
        [label in {"embedding", "stack_norm", "output_patch"} or label.endswith("/temporal") for label in labels]
    )
    return select, [label.replace("/temporal", "") for label in labels[select]]


def _plot_image(fig, ax, data, title, *, signed=True, extent=None, xlabel="Slot"):
    data = np.asarray(data)
    bound = max(float(np.max(np.abs(data))), 1e-8)
    image = ax.imshow(
        data,
        aspect="auto",
        interpolation="nearest",
        cmap="RdBu_r" if signed else "viridis",
        vmin=-bound if signed else 0,
        vmax=bound,
        extent=extent,
    )
    fig.colorbar(image, ax=ax, shrink=0.8, label="Forecast projection (°C)")
    ax.set(title=title, xlabel=xlabel)
    return image


def figure4(records):
    """Render a static evidence summary from transport archives."""
    if not records:
        raise ValueError("Figure 4 requires transport archives")
    discovery = [(m, a) for m, a in records if m.get("split") == "discovery"] or records
    detailed = [(m, a) for m, a in records if "mlstm_projected_delta" in a]
    replays = [(m, a) for m, a in records if "replay_forecast" in a]
    fig, grid = plt.subplots(3, 2, layout="constrained", figsize=(14, 11))
    (layer_ax, profile_ax), (m_ax, s_ax), (replay_ax, trace_ax) = grid
    fig.suptitle("Slot-to-forecast transport", fontsize=17)

    first = discovery[0][1]
    row_sel, labels = _stage_rows(first)
    lead_j = int(np.flatnonzero(first["transport_lead"] == 24)[0])
    population = np.stack(
        [np.abs(a["stage_projection"][0, :, row_sel, lead_j].sum(axis=-1)) for _, a in discovery]
    ).mean(axis=0)
    _plot_image(
        fig,
        layer_ax,
        population,
        f"Mean magnitude at +24 h, patch age {first['transport_age'][0]}",
        signed=False,
        extent=(0.5, 32.5, len(labels) - 0.5, -0.5),
    )
    layer_ax.set_yticks(range(len(labels)), labels, fontsize=8)
    layer_ax.set_ylabel("Embedding, temporal layer, readout")

    head = np.stack([a["head_projection"][0, :, :, :, lead_j] for _, a in discovery])
    absolute = np.abs(head).mean(axis=0)
    contrast = absolute[:2].mean(axis=0) - absolute[2:].mean(axis=0)
    paths = (
        replays[0][1]["replay_head_path"][:, :2]
        if replays
        else [np.unravel_index(x, contrast.shape) for x in np.argsort(-contrast.ravel(), kind="stable")[:2]]
    )
    for layer, h in paths:
        profile_ax.plot(range(1, 33), absolute[:, layer, h], label=f"Layer {layer}, head {h}")
    profile_ax.set(
        title="Forecast-projected responses at ranked interfaces",
        xlabel="Slot",
        ylabel="Mean |projection| at +24 h (°C)",
        xlim=(1, 32),
    )
    profile_ax.axvspan(0.5, 2.5, color="#e0e7f2", zorder=-1)
    profile_ax.legend(frameon=False)

    if detailed:
        metadata, archive = detailed[0]
        j = int(np.flatnonzero(archive["detail_lead"] == 24)[0])
        arr = archive["mlstm_projected_delta"][:, :4, j]
        centered = (arr[:, 1::2] - arr[:, ::2]).sum(axis=0).mean(axis=0) / 2
        ranked_heads = {layer: h for layer, h, _ in archive.get("replay_head_path", [])}
        m_head = ranked_heads.get(archive["detail_layer"][0], int(np.abs(centered).sum(axis=(1, 2)).argmax()))
        n = centered.shape[-1]
        lower = max(int(archive["detail_source_token"].min()) - 3, 0)
        upper = min(int(archive["transport_receiver_token"][-1]) + 1, n)
        cropped = centered[m_head, lower:upper, lower:upper]
        _plot_image(
            fig,
            m_ax,
            cropped,
            f"mLSTM layer {archive['detail_layer'][0]}, head {m_head}, {metadata['case_id']}",
            extent=(lower - 0.5, upper - 0.5, upper - 0.5, lower - 0.5),
            xlabel="Source token",
        )
        m_ax.set_ylabel("Receiver token")
        st = archive["slstm_write_delta"][:4, j]
        centered_s = (st[1::2] - st[::2]).mean(axis=0) / 2
        s_head = ranked_heads.get(archive["detail_layer"][1], int(np.abs(centered_s).sum(axis=(1, 2)).argmax()))
        write_order = np.argsort(archive["detail_source_token"])
        _plot_image(
            fig,
            s_ax,
            centered_s[s_head, lower:upper][:, write_order],
            f"sLSTM layer {archive['detail_layer'][1]}, head {s_head}, {metadata['case_id']}",
            extent=(-0.5, len(archive["detail_source_token"]) - 0.5, upper - 0.5, lower - 0.5),
            xlabel="Write token",
        )
        s_ax.set_xticks(range(len(write_order)), archive["detail_source_token"][write_order])
        s_ax.set_ylabel("Receiver token")
        gate = list(archive["slstm_state_name"]).index("iz")
        clean = archive["slstm_state_clean"][gate, :, s_head]
        change = archive["slstm_state_delta"][1, gate, :, s_head]
        trace_ax.plot(np.arange(lower, upper), clean[lower:upper], label="Clean write")
        trace_ax.plot(np.arange(lower, upper), (clean + change)[lower:upper], "--", label="Slot 1 plus arm")
        trace_delta_ax = trace_ax.twinx()
        trace_delta_ax.plot(np.arange(lower, upper), change[lower:upper], color="#9b314a", alpha=0.85)
        trace_delta_ax.set_ylabel("Signed change", color="#9b314a")
        trace_delta_ax.tick_params(axis="y", colors="#9b314a")
        trace_ax.set(title="sLSTM paired write trace, mean over channels", xlabel="Receiver token", ylabel="Mean i × z")
        trace_ax.legend(frameon=False)
    else:
        for axis in (m_ax, s_ax, trace_ax):
            axis.text(0.5, 0.5, "Detailed recurrent traces unavailable", transform=axis.transAxes, ha="center")
            axis.set_axis_off()

    if replays:
        all_modes = list(dict.fromkeys(mode for _, archive in replays for mode in archive["replay_modes"]))
        slots = np.arange(1, 33)
        for mode in all_modes:
            if mode.startswith("second_sham"):
                continue  # Available in the linked view and paired estimates.
            magnitudes = []
            for _, archive in replays:
                indices = np.flatnonzero(archive["replay_modes"] == mode)
                if len(indices):
                    forecast = archive["replay_forecast"][indices[0], 0, :, :, :24]
                    magnitudes.append(np.abs(_centered(forecast)).mean(axis=-1))
            label = mode.replace("_", " ")
            if len(magnitudes) != len(replays):
                label += f" ({len(magnitudes)} cases)"
            replay_ax.plot(slots, np.mean(magnitudes, axis=0), label=label, linestyle="--" if "sham" in mode else "-")
        replay_ax.set(
            title="Paired interface removal and reinjection", xlabel="Slot", ylabel="Mean |response| (°C)", xlim=(1, 32)
        )
        replay_ax.axvspan(0.5, 2.5, color="#e0e7f2", zorder=-1)
        replay_ax.legend(frameon=False, ncol=2, fontsize=8)
    else:
        replay_ax.text(0.5, 0.5, "Paired replay unavailable", transform=replay_ax.transAxes, ha="center")
        replay_ax.set_axis_off()
    return fig


def _number_list(values):
    return np.asarray(values, dtype=float).round(7).tolist()


def _case_payload(metadata, archive):
    select, labels = _stage_rows(archive)
    stage = archive["stage_projection"][:, :, select].sum(axis=-1).transpose(0, 3, 2, 1)
    lead_index = archive["transport_lead"] - 1
    if "replay_forecast" in archive:
        modes = archive["replay_modes"].tolist()
        profiles = _centered(archive["replay_forecast"])[..., lead_index]
    else:
        modes = ["native"]
        profiles = _centered(archive["forecast"])[None, ..., lead_index]
    payload = {
        "name": f"{metadata['case_id']} · {metadata.get('exp10', metadata.get('split', ''))}",
        "ages": archive["transport_age"].tolist(),
        "leads": archive["transport_lead"].tolist(),
        "labels": labels,
        "layer": _number_list(stage),
        "modes": modes,
        "profiles": _number_list(profiles),
        "receiver": archive["transport_receiver_token"][lead_index].tolist(),
    }
    if "mlstm_projected_delta" in archive:
        start = int(archive["detail_source_token"].min()) - 3
        stop = int(archive["transport_receiver_token"][-1]) + 1
        m = archive["mlstm_projected_delta"][..., start:stop, start:stop]
        write_order = np.argsort(archive["detail_source_token"])
        s = archive["slstm_write_delta"][..., start:stop, :][..., write_order]
        payload["details"] = {
            "slots": archive["detail_slot"].tolist(),
            "leads": archive["detail_lead"].tolist(),
            "layers": archive["detail_layer"].tolist(),
            "offset": start,
            "source": archive["detail_source_token"][write_order].tolist(),
            "route": _number_list(_centered(m.reshape(m.shape[0], -1, 2, *m.shape[2:]), axis=2)),
            "write": _number_list(_centered(s.reshape(-1, 2, *s.shape[1:]), axis=1)),
            "gateNames": archive["slstm_state_name"].tolist(),
            "clean": _number_list(archive["slstm_state_clean"][:, start:stop]),
            "plus": _number_list(archive["slstm_state_delta"][1::2, :, start:stop]),
            "minus": _number_list(archive["slstm_state_delta"][::2, :, start:stop]),
            "cleanRoute": _number_list(archive["mlstm_routing_clean"][:, start:stop, start:stop]),
            "routePlus": _number_list(archive["mlstm_routing_delta"][1::2, :, start:stop, start:stop]),
            "routeMinus": _number_list(archive["mlstm_routing_delta"][::2, :, start:stop, start:stop]),
            "gateSaliency": _number_list(archive["slstm_gate_saliency"][..., start:stop]),
        }
    return payload


def figure4_interactive(records):
    """Build a self-contained HTML explorer linked by actual slot and token coordinates."""
    if not records:
        raise ValueError("The transport explorer requires saved case arrays")
    cases = json.dumps([_case_payload(m, a) for m, a in records], separators=(",", ":"), allow_nan=False)
    return _HTML.replace("ARCHIVED_CASES", cases.replace("<", r"\u003c"))


_HTML = r"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>TiRex-2 slot transport</title>
<style>
  :root {color-scheme:light; font:16px/1.45 system-ui,sans-serif; color:#15253d; background:#f3f5fa}
  body{margin:0 auto;padding:24px;max-width:1180px} h1{margin:0 0 18px;font-size:1.75rem}
  h2{margin:0 0 .45rem;font-size:1.05rem} p{margin:.5rem 0}.options{display:flex;flex-wrap:wrap;gap:12px}
  label{display:grid;gap:4px;font-size:.88rem}select{font:inherit;padding:.45rem;border:1px solid #6f7c96;
  border-radius:5px;background:white;color:#15253d}
  .panels{display:grid;grid-template-columns:repeat(auto-fit,minmax(335px,1fr));gap:14px;margin-top:16px}
  section{background:white;border:1px solid #e0e7f2;border-radius:8px;padding:14px;min-width:0}
  canvas{width:100%;height:auto;display:block;cursor:crosshair} output{display:block;font-variant-numeric:tabular-nums}
</style>
<h1>Slot-to-forecast transport</h1>
<div class="options">
 <label>Weather case <select id="case"></select></label><label>Patch age <select id="age"></select></label>
 <label>Forecast lead <select id="lead"></select></label><label>Slot <select id="slot"></select></label>
 <label>Head <select id="head"></select></label><label>Replay <select id="mode"></select></label>
 <label>Recurrent map <select id="term"></select></label>
 <label>sLSTM trace <select id="gate"></select></label>
</div>
<div class="panels">
 <section><h2>Signed layer projection</h2><canvas id="layers" width="590" height="340"></canvas>
 <p>Click a cell to choose its slot. Each row sums over receiver tokens.</p><output id="layerValue"></output></section>
 <section><h2>Source and receiver tokens</h2><canvas id="map" width="590" height="340"></canvas>
 <output id="mapValue"></output></section>
 <section><h2>Paired recurrent trace</h2><canvas id="trace" width="590" height="252"></canvas>
 <output id="traceValue"></output></section>
 <section><h2>Signed forecast response</h2><canvas id="profile" width="590" height="252"></canvas>
 <output id="forecastValue"></output></section>
</div>
<script>
const data=ARCHIVED_CASES;
const e=id=>document.getElementById(id);
function choose(id, values, names=values) {
 const select=e(id), prior=select.value;
 select.replaceChildren(...values.map((v,i)=>new Option(names[i],v)));
 if(values.map(String).includes(prior)) select.value=prior;
}
const range=(n, offset=0)=>Array.from({length:n},(_,i)=>i+offset);
choose("case",range(data.length),data.map(x=>x.name));
choose("head",range(4)); choose("slot",range(32,1));
choose("term",["value","routing","interaction","write"],["mLSTM value","mLSTM routing","mLSTM interaction","sLSTM write"]);
let selectedLayer=0, selectedSource=0, selectedReceiver=0, layerDims=[15,32], mapDims=[1,1];
const plotMargin=54;
function drawHeat(canvas,matrix,axisX,axisY,columns,rows,pointer) {
 const g=canvas.getContext("2d"), width=canvas.width-plotMargin-12, height=canvas.height-43;
 const ni=matrix.length, nj=matrix[0].length, dx=width/nj, dy=height/ni;
 g.clearRect(0,0,canvas.width,canvas.height);g.font="13px system-ui";g.fillStyle="#15253d";
 const cap=Math.max(1e-8,...matrix.flat().map(Math.abs));
 matrix.forEach((row,i)=>row.forEach((v,j)=>{
   const a=Math.min(1,Math.abs(v)/cap);
   const target=v>=0?[169,34,55]:[28,92,162];
   const rgb=target.map(x=>Math.round(247*(1-a)+x*a));
   g.fillStyle=`rgb(${rgb})`;g.fillRect(plotMargin+dx*j,10+dy*i,dx+.5,dy+.5);
 }));
 g.fillStyle="#15253d";
 rows.forEach((v,i)=>{if(ni<=16||i%4===0)g.fillText(v,4,14+dy*(i+.48));});
 columns.forEach((v,j)=>{if(nj<=8||j%4===0)g.fillText(v,plotMargin+dx*j,canvas.height-18);});
 g.fillText(axisX,plotMargin+width/2-35,canvas.height-3);
 if(axisY)g.fillText(axisY,2,canvas.height-3);
 if(pointer) {
   g.lineWidth=2;g.strokeStyle="#102542";
   g.strokeRect(plotMargin+dx*pointer[1],10+dy*pointer[0],dx,dy);
 }
}
function drawLines(canvas, series, selection, names) {
 const g=canvas.getContext("2d"), all=series.flat(), colors=["#174a8b","#bb3344","#218067"];
 g.clearRect(0,0,canvas.width,canvas.height);g.font="13px system-ui";
 const min=Math.min(...all,0), max=Math.max(...all,1e-8), span=max-min;
 const step=(canvas.width-plotMargin-14)/(series[0].length-1), height=canvas.height-47;
 const y=v=>9+(max-v)*height/span;
 g.fillStyle="#15253d";g.fillText(max.toPrecision(3),4,15);g.fillText(min.toPrecision(3),4,9+height);
 g.strokeStyle="#ccd5e5";g.beginPath();g.moveTo(plotMargin,y(0));g.lineTo(canvas.width-14,y(0));g.stroke();
 if(selection>=0) {
   const x=plotMargin+step*selection;
   g.strokeStyle="#a9b5c8";g.beginPath();g.moveTo(x,9);g.lineTo(x,9+height);g.stroke();
 }
 series.forEach((items,j)=>{
   g.strokeStyle=colors[j];g.lineWidth=2;g.beginPath();
   items.forEach((v,i)=>i===0?g.moveTo(plotMargin+step*i,y(v)):g.lineTo(plotMargin+step*i,y(v)));
   g.stroke();g.fillStyle=colors[j];g.fillText(names[j],plotMargin+100*j,canvas.height-8);
 });
}
function clear(id) {const c=e(id); c.getContext("2d").clearRect(0,0,c.width,c.height);}
function refresh() {
 const c=data[Number(e("case").value)];
 choose("age",c.ages);choose("lead",c.leads,c.leads.map(x=>`+${x} h`));choose("mode",c.modes);
 const age=c.ages.indexOf(Number(e("age").value)), lead=c.leads.indexOf(Number(e("lead").value));
 const slot=Number(e("slot").value)-1, head=Number(e("head").value), mode=c.modes.indexOf(e("mode").value);
 const layer=c.layer[age][lead], d=c.details, term=e("term").value;
 if(d) {
   const firstGate=e("gate").options.length===0;
   choose("gate",d.gateNames);
   if(firstGate)e("gate").value="iz";
 }
 e("gate").disabled=!d||term!=="write";
 layerDims=[layer.length,32];
 drawHeat(e("layers"),layer,"Slot","Layer",range(32,1),c.labels,[selectedLayer,slot]);
 e("layerValue").textContent=`${c.labels[selectedLayer]}, slot ${slot+1}: ${layer[selectedLayer][slot].toPrecision(4)} °C`;
 const forecast=c.profiles[mode][age].map(l=>l[lead]);
 drawLines(e("profile"),[forecast],slot,["Replay response"]);
 const native=c.profiles[0][age][slot][lead];
 e("forecastValue").textContent=`Slot ${slot+1}, receiver ${c.receiver[lead]}, +${c.leads[lead]} h: ${forecast[slot].toPrecision(4)} °C (${(forecast[slot]-native).toPrecision(3)} °C relative to native)`;
 const i=d?d.slots.indexOf(slot+1):-1, j=d?d.leads.indexOf(c.leads[lead]):-1;
 if(!d||i<0||j<0||age!==0) {
   clear("map");clear("trace");mapDims=[0,0];
   e("mapValue").textContent=d?`Detailed maps use age ${c.ages[0]}, slots ${d.slots.join(", ")} and leads ${d.leads.join(", ")} h.`:"Detailed maps unavailable for this context.";
   e("traceValue").textContent="";return;
 }
 const recurrent=term==="write", terms=["value","routing","interaction"];
 const map=recurrent?d.write[i][j][head]:d.route[terms.indexOf(term)][i][j][head];
 mapDims=[map.length,map[0].length];
 const receivers=range(map.length,d.offset), sources=recurrent?d.source:range(map[0].length,d.offset);
 selectedReceiver=Math.min(selectedReceiver,map.length-1);selectedSource=Math.min(selectedSource,map[0].length-1);
 drawHeat(e("map"),map,"Source token","Receiver",sources,receivers,[selectedReceiver,selectedSource]);
 e("mapValue").textContent=`Layer ${d.layers[recurrent?1:0]}, head ${head}, source ${sources[selectedSource]}, receiver ${receivers[selectedReceiver]}: ${map[selectedReceiver][selectedSource].toPrecision(4)} °C`;
 if(recurrent) {
   const state=e("gate").value;
   const k=d.gateNames.indexOf(state), clean=d.clean[k].map(x=>x[head]);
   const plus=d.plus[i][k].map((x,t)=>clean[t]+x[head]), minus=d.minus[i][k].map((x,t)=>clean[t]+x[head]);
   drawLines(e("trace"),[clean,plus,minus],selectedReceiver,["Clean","Plus","Minus"]);
   const gates=["i","f","z","o"], gate=gates.indexOf(state);
   let note=`sLSTM ${state==="iz"?"input write i × z":state}, averaged over channels.`;
   if(gate>=0) note+=` Mean gate saliency at receiver: ${d.gateSaliency[j][gate][selectedReceiver].toPrecision(3)} °C.`;
   e("traceValue").textContent=note;
 } else {
   const clean=d.cleanRoute[head].map(x=>x[selectedSource]);
   const plus=d.routePlus[i][head].map((x,t)=>clean[t]+x[selectedSource]);
   const minus=d.routeMinus[i][head].map((x,t)=>clean[t]+x[selectedSource]);
   drawLines(e("trace"),[clean,plus,minus],selectedReceiver,["Clean","Plus","Minus"]);
   e("traceValue").textContent=`mLSTM signed mixing from source token ${sources[selectedSource]}.`;
 }
}
function hit(event,canvas,[nr,nc]) {
 const bb=canvas.getBoundingClientRect();
 const x=(event.clientX-bb.left)*canvas.width/bb.width-plotMargin;
 const y=(event.clientY-bb.top)*canvas.height/bb.height-10;
 const r=Math.floor(y/(canvas.height-43)*nr),c=Math.floor(x/(canvas.width-plotMargin-12)*nc);
 return r>=0&&r<nr&&c>=0&&c<nc?[r,c]:null;
}
e("layers").onclick=event=>{
 const cell=hit(event,e("layers"),layerDims);if(!cell)return;
 selectedLayer=cell[0];e("slot").value=cell[1]+1;refresh();
};
e("map").onclick=event=>{
 const cell=hit(event,e("map"),mapDims);if(!cell)return;
 [selectedReceiver,selectedSource]=cell;refresh();
};
document.querySelectorAll("select").forEach(s=>s.onchange=refresh);
refresh();
</script></html>"""
