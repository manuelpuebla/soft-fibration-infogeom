# Modelos nulos para dos afirmaciones de FormalGen (main.tex:290, 300, 445, 448)
# 1) Rango esperado para recuperar k de K positivos si los K están al azar entre los primeros M candidatos
def rank_for(k, K, M): return k * (M + 1) / (K + 1)
print("pantalla primero (azar dentro de 1013):", round(rank_for(100, 220, 1013), 1), "| paper 455")
print("tipado (azar dentro de 7379):", round(rank_for(100, 220, 7379), 1), "| paper 3148")
print("KG (azar sobre 33631):", round(rank_for(100, 220, 33631), 1), "| paper 15166")
print("1-455/15166 =", round(1 - 455/15166, 4), "| 1-1013/33631 =", round(1 - 1013/33631, 4))
# 2) Crecimiento con submuestras al azar de n de 32 mecanismos: un objeto que involucra j mecanismos
#    entra con probabilidad n(n-1)...(n-j+1)/(32*31*...)
def p(n, j):
    num = den = 1
    for i in range(j): num *= (n - i); den *= (32 - i)
    return num / den
for name, total, j, med in [("leyes", 234, 1, 58), ("cadenas 2", 4766, 2, 175), ("cadenas 3", 14872, 3, None), ("cadenas 4", 40015, 4, None)]:
    print(f"{name}: E[n=8] = {total*p(8,j):.1f}  factor esperado 8->32 = {1/p(8,j):.1f}" + (f"  | paper mediana {med}, factor {total/med:.1f}" if med else ""))
