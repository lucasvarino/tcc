"""Exporta tabelas e relatório de um estudo de fusão Da-TACOS auditado."""

import argparse
import csv
import json
from pathlib import Path

NAMES={"mfcc_htk":"MFCC-HTK","chroma_cens":"Chroma-CENS","move":"MOVE"}
STRATEGIES={"single":"isolado","mean":"média","weighted_mean":"média ponderada","logistic_regression":"regressão logística"}


def write_report(root: Path) -> None:
    report=json.loads((root/"summary.json").read_text())
    audit=json.loads((root/"audit.json").read_text())
    if report["status"]!="completed" or audit["status"]!="passed":
        raise ValueError("Relatório requer execução e auditoria concluídas.")
    for name in ("summary.csv","fold_metrics.csv","query_metrics.csv","report.md","comparison.html"):
        if (root/name).exists():raise FileExistsError(root/name)
    rows=[]
    for condition,result in report["conditions"].items():
        label=" + ".join(NAMES.get(name,name) for name in result["branches"])
        rows.append({"condition_id":condition,"representations":label,"strategy":result["strategy"],
                     "query_count":result["query_count"],**result["metrics"]})
    with (root/"summary.csv").open("w",newline="") as output:
        writer=csv.DictWriter(output,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    folds=[]
    gallery_sizes=[]
    with (root/"query_metrics.csv").open("w",newline="") as output:
        writer=None
        for fold in range(report["fold_count"]):
            path=root/f"fold_{fold}"
            fold_summary=json.loads((path/"metrics.json").read_text())
            for condition,result in fold_summary.items():
                folds.append({"condition_id":condition,"fold_id":fold,"query_count":result["query_count"],
                              "gallery_size":result["gallery_size"],**result["metrics"]})
                gallery_sizes.append(result["gallery_size"])
            with (path/"query_metrics.jsonl").open() as stream:
                for line in stream:
                    query=json.loads(line)
                    row={k:query[k] for k in ("condition_id","fold_id","query_id","work_id","gallery_size","relevant_count")}
                    row.update(query["metrics"])
                    if writer is None:
                        writer=csv.DictWriter(output,fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
    with (root/"fold_metrics.csv").open("w",newline="") as output:
        writer=csv.DictWriter(output,fieldnames=list(folds[0]))
        writer.writeheader()
        writer.writerows(folds)
    neural=next(r for r in rows if r["condition_id"]=="single:move")
    primary=audit["primary_comparison"]
    tracks=report["provenance"]["tracks"]
    diagnostics=report["provenance"]["feature_diagnostics"]
    lines=["# Fusão de representações tradicionais e MOVE no Da-TACOS","",
        f"Execução: `{report['experiment_id']}`, concluída em {report['completed_at']}.","",
        f"{len(tracks)} performances utilizáveis, {neural['query_count']} queries, "
        f"{report['fold_count']} folds por obra; galerias de {min(gallery_sizes)} a {max(gallery_sizes)} candidatos por query.","",
        "## Protocolo","",
        "MFCC-HTK e Chroma-CENS oficiais, resumidos por média temporal, com cosseno; "
        "MOVE congelado de 16.000 dimensões, com distância euclidiana quadrática dividida pela dimensão. "
        "Essas representações tradicionais diferem do MFCC manual e do Chroma-CQT usados no Covers80.","",
        "A média temporal descarta a evolução da sequência. As conclusões sobre complementaridade "
        "ficam restritas a esses resumos e ao matcher cosseno; este estudo não avalia "
        "DTW, alinhamento local ou invariância explícita à transposição nas features tradicionais.","",
        "As obras de treino e teste são disjuntas em cada fold. Singletons são apenas candidatos de sua partição. "
        "Todas as condições usam as mesmas queries e galerias completas, excluindo self-match. "
        "O protocolo difere do benchmark oficial com 15.000 candidatos; não comparar diretamente com MAP 0,507.","",
        "O treino usa todos os pares positivos dirigidos e 32 negativos por query, amostrados apenas no treino. "
        "A avaliação não amostra negativos. Normalização standard é ajustada no treino correspondente. "
        "A regressão escolhe C entre 0,01, 0,1, 1 e 10 por MAP em três folds internos agrupados por obra. "
        "Nenhuma condição ou peso foi escolhido pelos resultados do teste.","",
        "Pesos relativos predefinidos: MFCC-HTK=1, Chroma-CENS=1, MOVE=2; normalizados em cada subconjunto. "
        "A dupla tradicional tem pesos iguais e portanto coincide com a média por construção.","",
        "As probabilidades da regressão refletem a distribuição de pares amostrados para treino; "
        "não constituem calibração probabilística para a prevalência real da galeria.","",
        "Recall@K mede a fração dos relevantes recuperada nas primeiras K posições. "
        "Com 12 versões relevantes por query, Recall@1 tem máximo 1/12. "
        "MR1 é o rank do primeiro relevante; valores menores são melhores.","",
        "## Resultados","",
        "| Representações | Estratégia | MAP | MRR | Recall@1 | Recall@5 | Recall@10 | MR1 |",
        "|---|---|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {row['representations']} | {STRATEGIES[row['strategy']]} | {row['map']:.6f} | "
            f"{row['mrr']:.6f} | {row['recall_at_1']:.6f} | {row['recall_at_5']:.6f} | "
            f"{row['recall_at_10']:.6f} | {row['mr1']:.4f} |")
    if primary:
        low,high=primary["bootstrap_95_interval"]
        lines.extend(["","## Comparação primária predefinida","",
            f"Regressão nas três representações versus MOVE isolado: ΔMAP = {primary['delta_map']:+.6f}; "
            f"intervalo bootstrap condicional de 95% [{low:+.6f}, {high:+.6f}], "
            f"com {primary['samples']} reamostragens por obra e seed {primary['seed']}.","",
            "O intervalo é condicionado aos folds e modelos salvos; não refaz o treinamento em cada "
            "reamostragem. As demais comparações são descritivas. Não selecionar um método final "
            "apenas pelo melhor resultado de teste desta família."])
    lines.extend(["","## Features e qualidade dos dados",""])
    for name,info in diagnostics.items():
        source=json.loads((root/"source_manifests"/(name+".json")).read_text())
        axis=info["configuration"]["spec"]["frame_axis"]
        frames=sum(member["shape"][axis] for member in source["members"].values())
        percentage=100*info["invalid_frames"]/frames
        lines.append(f"- {NAMES.get(name,name)}: {info['tracks_with_invalid_frames']} faixas com frames não finitos; "
                     f"{info['invalid_frames']} de {frames} frames inválidos ({percentage:.4f}%); "
                     f"MD5 oficial verificado: `{info['source_archive_md5']}`.")
    exclusions=report["provenance"]["exclusions"]
    lines.extend(["",f"Exclusões integrais comuns a todas as condições: {len(exclusions)}. "
        "MFCC usa a média somente dos frames cujos 13 coeficientes são finitos; não há imputação. "
        "Faixas sem representação utilizável são excluídas de todas as condições antes dos folds. "
        "O manifesto mantém motivos, hashes HDF5 e contagens de frames.","",
        "## Auditoria e armazenamento","",
        f"{audit['query_rankings_checked']} rankings tiveram métricas verificadas; "
        f"{audit['full_rankings_recomputed_with_scalar_models']} rankings completos foram recalculados "
        "com os modelos escalares recarregados. "
        f"Foram conferidos {audit['training_pairs_checked']} pares de treino e reajustados "
        f"{audit['logistic_models_independently_refitted']} modelos de regressão a partir desses pares.","",
        f"Também foram recalculados diretamente das representações, em NumPy float64, "
        f"{sum(c['pairs'] for c in audit.get('source_score_checks',{}).values())} scores brutos; "
        "os erros de precisão float32/float64 estão registrados no audit.json.","",
        "Scores brutos simétricos de todos os pares ficam em caches triangulares float32, com hashes. "
        "Os resultados persistem top-10 e ranks de todos os relevantes, além das métricas por query. "
        "O ranking completo pode ser reconstruído dos caches e modelos; não foi duplicado em arquivos gigantes.","",
        "Configuração, versões, código e manifestos estão em config.json/config.yaml, source_snapshot/ "
        "e source_manifests/. Cada fold contém splits, amostras de treino, normalizadores, "
        "modelos JSON/joblib, seleção interna, métricas e checkpoint com hashes.","",
        "Os dados são features pré-extraídas oficiais, não áudio: https://zenodo.org/records/4717628. "
        "Esta avaliação não reproduz a extração tradicional do Covers80 nem as fusões neurais de Doras et al."])
    precision=audit.get("source_score_checks",{}).get("move")
    if precision:
        lines.extend(["","## Precisão numérica","",
            f"Os {precision['float32_reference_exact_pairs']} pares MOVE auditados coincidiram exatamente "
            "com uma reexecução independente da fórmula float32 nos blocos originais. "
            f"A maior diferença para distância estável em float64 foi "
            f"{precision['max_absolute_error_float32_vs_float64']:.9g}. "
            f"{precision['float64_diagnostic_tolerance_exceedances']} par excedeu a tolerância diagnóstica "
            "de 1e-6 + 5e-5 × distância float64, por cancelamento perto de zero.","",
            "A aceitação dos scores neurais exige igualdade com a fórmula float32 e diferença "
            "float64 dentro do limite de arredondamento gamma_(D+4) × "
            "média(a²+b²+2|ab|), com gamma_k = ku/(1-ku), u = eps_float32/2. "
            "O audit.json preserva os erros e critérios. A convenção float32 foi definida "
            "antes da avaliação, seguindo o benchmark MOVE."])
    (root/"report.md").write_text("\n".join(lines)+"\n")
    payload=json.dumps(rows).replace("<","\\u003c")
    html='''<!DOCTYPE html><html lang="pt-BR"><head><meta charset="utf-8"><style>
body{margin:0;color:var(--foreground);font-family:var(--font-sans);font-size:14px;line-height:1.45}
h3{margin:10px 0 5px;font-size:17px}p{margin:5px 0 14px;color:var(--muted-foreground)}
.controls{display:flex;gap:12px;flex-wrap:wrap;margin:14px 0}select{font:inherit;color:var(--foreground);background:var(--secondary);border:1px solid var(--border);border-radius:var(--radius);padding:7px}
.row{margin:12px 0}.label{display:flex;justify-content:space-between;gap:15px;font-size:13px;margin-bottom:4px}.label span{flex:1}.track{height:12px;background:var(--secondary);border-radius:4px}.bar{height:12px;border-radius:4px}
.axis{display:flex;justify-content:space-between;color:var(--muted-foreground);font-size:12px}.note{padding:14px;background:var(--secondary);border-radius:var(--radius);margin-top:18px}
</style></head><body><h3>Fusões no Da-TACOS · cinco folds por obra</h3><p id="context"></p>
<div class="controls"><label>Métrica <select id="metric"><option value="map">MAP</option><option value="recall_at_1">Recall@1</option><option value="mrr">MRR</option><option value="recall_at_10">Recall@10</option><option value="mr1">MR1 (menor é melhor)</option></select></label>
<label>Estratégia <select id="strategy"><option value="all">Todas</option><option value="single">Isoladas</option><option value="mean">Média</option><option value="weighted_mean">Média ponderada</option><option value="logistic_regression">Regressão</option></select></label></div>
<div id="chart"></div><div class="axis"><span>0</span><span id="limit"></span></div>
<div class="note">Galerias completas dentro do fold de teste, comuns a todas as condições. Este protocolo tem menos candidatos por query que o benchmark oficial; os valores não são diretamente comparáveis ao MAP 0,507.<br>Pesos e combinações predefinidos; seleção de C somente em validação interna.</div>
<script>const data=PAYLOAD;const names={single:"isolado",mean:"média",weighted_mean:"ponderada",logistic_regression:"regressão"};
const colors={single:"--chart-1",mean:"--chart-2",weighted_mean:"--chart-3",logistic_regression:"--chart-4"};
const format=new Intl.NumberFormat('pt-BR',{minimumFractionDigits:4,maximumFractionDigits:4});
document.getElementById('context').textContent='CONTEXT';
function draw(){const metric=document.getElementById('metric').value;const strategy=document.getElementById('strategy').value;
const rows=data.filter(r=>strategy==='all'||r.strategy===strategy).sort((a,b)=>metric==='mr1'?a[metric]-b[metric]:b[metric]-a[metric]);
const max=metric==='mr1'?Math.ceil(Math.max(...rows.map(r=>r[metric]))/10)*10:1;const chart=document.getElementById('chart');chart.replaceChildren();
for(const r of rows){const row=document.createElement('div');row.className='row';const label=document.createElement('div');label.className='label';const name=document.createElement('span');name.textContent=r.representations+' · '+names[r.strategy];const value=document.createElement('strong');value.textContent=format.format(r[metric]);label.append(name,value);const track=document.createElement('div');track.className='track';const bar=document.createElement('div');bar.className='bar';bar.style.width=(r[metric]/max*100)+'%';bar.style.background='var('+colors[r.strategy]+')';track.append(bar);row.append(label,track);chart.append(row)}document.getElementById('limit').textContent=format.format(max)}
document.getElementById('metric').onchange=draw;document.getElementById('strategy').onchange=draw;draw();</script></body></html>'''
    context=f"{len(tracks)} faixas · {neural['query_count']} queries · {min(gallery_sizes)}–{max(gallery_sizes)} candidatos por query · 15 condições"
    (root/"comparison.html").write_text(html.replace("PAYLOAD",payload).replace("CONTEXT",context))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    args=parser.parse_args()
    write_report(args.directory)
