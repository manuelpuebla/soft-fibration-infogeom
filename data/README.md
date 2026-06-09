# Datos

Este directorio **no** versiona datos crudos (son de terceros). Para obtenerlos:

```bash
bash data/download.sh
```

Eso descarga las redes de regulación génica de **Makse** (*E. coli*, levadura, *B. subtilis*)
desde [makselab/fibrationData](https://github.com/makselab/fibrationData) y las extrae en
`data/makse/` (usadas por H7.6, `src/biodata.py`). Ver `THIRD_PARTY.md`.
