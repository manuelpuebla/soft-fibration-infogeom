# Fibraciones suaves: geometría de la información, de GDL a la atención de los LLMs

Programa experimental que extiende las **simetrías de fibración en Geometric Deep Learning**
(Velarde, Parra, Boldi, Makse — [arXiv:2408.15894](https://arxiv.org/abs/2408.15894)) con una
**lente de geometría de la información** (Bregman/KL, Fisher–Rao, familia α sobre el símplex).

> **Tesis.** Una fibración suave es la elección de un punto en una **superficie de trade-off**:
> su estructura es la tensión **fidelidad↔separabilidad** (ANOVA de Bregman, `within+between=total`),
> con dos palancas — **resolución K** y **geometría**. La geometría correcta es **la que matchea el
> ruido** (la *dualidad*: additive→L2, logit/dirichlet→KL, picudo→Fisher–Rao); elegir K es un
> problema variacional abierto. La info-geometría **no es monolítica** (KL/Bregman vs Fisher–Rao).

**Documento estrella:** [`research/consolidado-investigacion.pdf`](research/consolidado-investigacion.pdf)
(la nota de investigación completa; fuente en `.md` y `.tex`).

Dos aportes: **(1) a GDL/Velarde** — fibración suave/distribucional, robusta donde la exacta es
quebradiza, validada en las redes biológicas de Makse; **(2) a LLMs/atención** — el ruido de la
atención es info-geométrico, las cabezas son fibras suaves podables, y la geometría apareada para
atención cruda es Fisher–Rao (no KL).

---

## Estructura del repo

```
src/        código original: librería (divergencias, fibración, features...) + runners run_*.py
tests/      83 tests de infraestructura (la puerta de correctitud)
results/    salidas de los experimentos: *.csv (datos) + fig_*.png (figuras)  <- evidencia versionada
research/   narrativa: consolidado (md/tex/pdf), REGISTRO (tabla maestra), interpretaciones, bitácora
data/       NO datos crudos -- download.sh baja la red biológica de Makse
scripts/    setup_external.sh clona los repos de referencia (cross-checks)
reproduce.sh        un comando: venv + tests + experimentos núcleo
THIRD_PARTY.md      código/datos/modelos ajenos (URLs, commits, licencias) -- no redistribuidos
```

## Reproducir (por niveles)

**Núcleo** (sintético, sin descargas):
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest tests/ -q                 # 83 tests
bash reproduce.sh                # tests + experimentos sintéticos -> regenera results/
```

**Sustrato real** (biología + transformers):
```bash
bash data/download.sh                  # redes de Makse (H7.6)
pip install -r requirements-llm.txt    # torch + transformers (H7.8); los modelos se bajan solos
python src/run_bio.py && python src/run_bio2.py
python src/run_attn.py && python src/run_attn2.py && python src/run_attn3.py
```

**Cross-checks opcionales** (validar nuestras implementaciones contra repos/oráculos de referencia):
```bash
bash scripts/setup_external.sh         # clona Berté + Velarde a su commit exacto
pip install -r requirements-ref.txt    # geomstats, pyBregMan (oráculos)
```

## Verificá los claims: hipótesis → script → evidencia

Cada afirmación es re-corrible. Tabla maestra completa (números + figuras) en
[`research/REGISTRO.md`](research/REGISTRO.md).

| Hipótesis | Script | Evidencia | Veredicto |
|---|---|---|---|
| **H2** info-geom > L2 (K oráculo, ruido apareado) | `src/run_main.py` | `results/recovery.csv`, `fig_recovery.png` | ✓ |
| **Dualidad e/m** centroide insesgado = MLE del ruido | `src/run_duality.py` | `results/duality.csv` | ✓ |
| **H6.1–3** tensión fidelidad↔sep.; el ratio predice ARI | `src/run_alpha.py` | `fig_pareto.png`, `fig_bregman_anova.png` | ✓ (Spearman +0.976) |
| **H7.1** suave robusto al ruido de topología | `src/run_topo.py` | `results/topo.csv`, `fig_topo.png` | ✓ |
| **H7.2** K(ε): jerarquía vs selección | `src/run_kepsilon.py` | `results/kepsilon.csv`, `fig_kepsilon.png` | ⚠️ jerarquía sí, selección abierta |
| **H7.3** OT vs info-geometría | `src/run_ot.py`, `run_otbary.py` | `results/ot.csv` | ⚠️ OT no vale |
| **H7.4** ¿confound del algoritmo? | `src/run_algo.py` | `results/algo.csv` | ❌ refutado |
| **H7.5** mirada dinámica / sincronización | `src/run_sync.py` | `results/sync.csv`, `fig_sync.png` | ✓ denoisa |
| **H7.6** fibración + dualidad en GRN reales | `src/run_bio.py`, `run_bio2.py` | stdout | ✓ |
| **H7.7** la frontera de fase es **el ruido** | `src/run_phase.py` | `results/phase.csv`, `fig_phase.png` | ✓ |
| **H7.8** geometría del ruido de atención | `src/run_attn*.py` | stdout | ✓ β=0.77; Fisher–Rao en crudo |
| **H6.6 / Real-transfer** (correcciones) | `src/run_eps_noise.py` | `results/eps.csv` | ⚠️ eran artefactos del ruido additive |

## Terceros, licencia y cita

- **Terceros:** este repo **no** redistribuye código/datos/modelos ajenos; se obtienen con los
  scripts (`data/download.sh`, `scripts/setup_external.sh`). Detalle en [`THIRD_PARTY.md`](THIRD_PARTY.md).
- **Licencia:** código original bajo [MIT](LICENSE).
- **Cita:** ver [`CITATION.cff`](CITATION.cff).
