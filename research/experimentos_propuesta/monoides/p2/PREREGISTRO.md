# Pre-registro de predicciones (escrito ANTES de correr nada) — 8-dic-2026

## E1 — Compuerta escalar (S_t = a_t S_{t-1} + v_t k_t^T, o_t = S_t q_t), 4 algoritmos por chunks en fp32, referencia secuencial fp64

Diseño 2x2: {espacio lineal, espacio log} x {usa inversos del monoide de transiciones, sólo operaciones del monoide}.
- frac-lin: Q*Gamma, K/Gamma (divide por productos acumulados)  -> lineal + inversos
- log-sub : exp(L_t - L_s), L = cumsum(log a)                   -> log + inversos (resta)
- seg-lin : prod_{i=s+1..t} a_i por cumprod enmascarado          -> lineal, sólo monoide
- seg-log : exp(sum_{i=s+1..t} log a_i) por cumsum enmascarado   -> log, sólo monoide
- rec32   : recurrencia secuencial fp32 (control)

Regla derivada del encuadre de monoides (R-inv): la robustez la decide el factor "inversos", no el factor "log".
Regla alternativa (folklore, R-log): la robustez la decide hacer las cuentas en espacio log.

Predicciones:
P1. Con Lambda_max (máxima log-decaída acumulada dentro de un chunk) chica (< 20), los cinco coinciden con la referencia a error relativo <= 1e-5.
P2. frac-lin: salidas no finitas o error > 1e-2 aparecen exactamente cuando Lambda_max supera ~88.7 (ln de FLT_MAX); umbral nítido.
P3. log-sub: sin compuertas cero, siempre finito; su error crece ~linealmente con Lambda_max (pendiente del orden de eps32 ~ 6e-8 por unidad de Lambda).
    Con compuertas exactamente 0: NaN (-inf - -inf).
P4. seg-lin y seg-log: finitos en todos los regímenes, incluidas compuertas 0; error acotado (<= 1e-5) e independiente de Lambda_max.
P5. Con compuertas 0, frac-lin da no finitos.
Refutación de R-inv: si log-sub resulta tan robusto como seg-log (sin NaN con ceros y sin deriva con Lambda), o si seg-lin falla.
Refutación de R-log: si seg-lin es robusto y log-sub falla (eso es lo que predice R-inv).

## E1b — DeltaNet (S_t = S_{t-1}(I - b k k^T) + b v k^T, ||k|| = 1), fp32 vs ref fp64
- frac : S_t = (S_0 + sum_s b v_s k_s^T Pi_s^{-1}) Pi_t  (inversos de productos de transiciones)
- seg  : productos de segmentos H_{s+1}...H_t calculados directo (sólo monoide)
- ut   : forma UT/WY: U = (I + diag(b) strict_lower(K K^T))^{-1} diag(b)(V - K S_0^T) (no invierte transiciones)
Predicciones:
P6. frac: error mínimo para b=2 (reflexiones, ortogonales: elementos de grupo bien condicionados) y para b chico; catastrófico (no finito o > 1e-1) en b=1 (proyectores, no invertibles); creciente al acercarse b a 1.
P7. seg y ut: error <= 1e-4 en b=1. ut puede degradarse cerca de b=2 con claves correlacionadas (eso no lo explica la regla de inversos: es crecimiento en la sustitución triangular).

## E2 — Softmax de una consulta como homomorfismo del monoide conmutativo libre al monoide (m, l, o) de softmax en línea
P8. Con el máximo (componente tropical): invariancia a tamaño y orden de chunks con error <= 1e-6 (fp32) y <= 1e-2 (fp16).
P9. Sin máximo: no finitos exactamente cuando algún score supera ln(FLT_MAX)=88.7 (fp32) o ln(65504)=11.09 (fp16); con el máximo nunca.
