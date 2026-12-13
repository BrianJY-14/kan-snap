#!/usr/bin/env python3
"""
evaluar.py — predice con unos pesos ya entrenados, sin entrenar nada.

PARA QUE SIRVE
--------------
El MLP base de este marco declara la misma arquitectura que el modelo de
referencia del grupo —`num_desc 256 128 64 64 1`, dos redes, 704 626
parametros— y entrena sobre configuraciones cuya identidad con las suyas esta
verificada. Aun asi sale unas 30 veces peor en fuerza y 72 en energia.

Hay tres causas posibles y solo una se puede descartar sin entrenar: que el
cauce de descriptores, fuerzas y evaluacion difiera del suyo. Este guion carga
los pesos del modelo de referencia en NUESTRO cauce y escribe las predicciones.
Si reproducen las que el caso base tiene guardadas, el cauce esta sano y la
brecha es de presupuesto o de receta. Si no, la causa esta aqui.

NO ENTRENA. No llama a perform_fit. Construye el objeto FitSnap, calcula los
descriptores, mete los pesos y llama a write_output, que es lo que emite
peratom.dat y perconfig.dat con `dump_peratom` y `dump_perconfig` activos.

USO
    python evaluar.py --raiz RAIZ --pesos ARCHIVO.pt --salida CARPETA
                      [--condicion 1_mlp_base] [--grupo todos]

COMPROBACION MINIMA ANTES DE USARLO EN SERIO
    Tomar el FitTorch_Pytorch.pt de una corrida propia ya terminada y
    evaluarlo con este guion sobre la misma particion. Las fuerzas predichas
    deben coincidir con el peratom.dat que esa corrida dejo. Si coinciden, el
    guion es fiable; si no, el fallo esta aqui y no en el modelo que se
    quiera medir despues.
"""

import argparse
import os
import sys
from pathlib import Path


def principal():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raiz", required=True, help="raiz del marco, la que tiene dataset/")
    ap.add_argument("--pesos", required=True, help="archivo .pt con los pesos a evaluar")
    ap.add_argument("--salida", required=True, help="carpeta donde escribir las predicciones")
    ap.add_argument("--condicion", default="1_mlp_base",
                    help="id de CONDICIONES que fija la arquitectura (por defecto 1_mlp_base)")
    ap.add_argument("--grupo", default="todos")
    ap.add_argument("--semilla", type=int, default=1111)
    args = ap.parse_args()

    raiz = Path(args.raiz).resolve()
    pesos = Path(args.pesos).resolve()
    salida = Path(args.salida).resolve()
    if not pesos.exists():
        sys.exit(f"ERROR: no existe {pesos}")
    salida.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from kan_lib import (ajustes_fitsnap, carpeta_datos, aplicar_todos_los_parches,
                         cambiar_arquitectura, CONDICIONES)
    aplicar_todos_los_parches()          # antes del primer import de fitsnap3lib
    import torch
    from fitsnap3lib.fitsnap import FitSnap

    cond = next((c for c in CONDICIONES if c[0] == args.condicion), None)
    if cond is None:
        sys.exit(f"ERROR: condicion desconocida {args.condicion}")
    _, capas, tipo_salida, kw = cond

    base = carpeta_datos(raiz)
    grupos = (sorted(d.name for d in base.iterdir() if d.is_dir())
              if args.grupo == "todos" else [g for g in args.grupo.split(",") if g])

    # epocas=0: el objeto se construye igual y nunca se llama a perform_fit.
    cfg = ajustes_fitsnap(base, semilla=args.semilla, epocas=0, grupos=grupos)
    fs = FitSnap(cfg, arglist=["--overwrite"])

    print(">> calculando descriptores (es la fase cara, no se puede evitar)")
    fs.scrape_configs()
    fs.process_configs()

    cambiar_arquitectura(fs, capas, salida=tipo_salida, kw=kw, semilla=args.semilla)

    # ---- cargar los pesos -------------------------------------------------
    bruto = torch.load(pesos, map_location=fs.solver.device, weights_only=False)
    estado = bruto
    for clave in ("model_state_dict", "state_dict", "model"):
        if isinstance(estado, dict) and clave in estado:
            estado = estado[clave]
            break
    if not isinstance(estado, dict):
        sys.exit(f"ERROR: {pesos.name} no contiene un state_dict reconocible "
                 f"(tipo {type(bruto).__name__})")

    objetivo = fs.solver.model.state_dict()
    faltan = [k for k in objetivo if k not in estado]
    sobran = [k for k in estado if k not in objetivo]
    distintas = [k for k in objetivo if k in estado
                 and tuple(objetivo[k].shape) != tuple(estado[k].shape)]
    print(f">> claves del modelo {len(objetivo)}, del archivo {len(estado)}")
    if faltan or distintas:
        print(f"   faltan en el archivo : {faltan[:6]}{' ...' if len(faltan) > 6 else ''}")
        print(f"   formas distintas     : {distintas[:6]}")
        sys.exit("ERROR: los pesos no encajan en esta arquitectura. Revisar "
                 "--condicion: debe ser la misma con la que se entrenaron.")
    if sobran:
        print(f"   el archivo trae {len(sobran)} claves de mas; se ignoran")

    fs.solver.model.load_state_dict(estado, strict=False)
    fs.solver.model.eval()
    print(">> pesos cargados")

    # ---- escribir predicciones, sin entrenar ------------------------------
    aqui = os.getcwd()
    os.chdir(salida)
    try:
        with torch.no_grad():
            fs.write_output()
    finally:
        os.chdir(aqui)

    # ---- comprobar que efectivamente salio algo ---------------------------
    esperados = ["peratom.dat", "perconfig.dat"]
    problemas = []
    for nombre in esperados:
        f = salida / nombre
        if not f.exists():
            problemas.append(f"{nombre} no se escribio")
            continue
        filas = sum(1 for _ in f.open()) - 1
        print(f">> {nombre}: {filas} filas")
        if filas < 10:
            problemas.append(f"{nombre} tiene {filas} filas, demasiado pocas")
    if problemas:
        print("\n".join("ERROR: " + p for p in problemas))
        sys.exit("write_output no produjo predicciones utilizables. Es la parte "
                 "de este guion que no se pudo probar fuera del cluster: si "
                 "falla aqui, el camino alternativo es llamar a perform_fit con "
                 "num_epochs=0 en vez de saltarlo.")
    print(f"\nlisto. Predicciones en {salida}")
    return 0


if __name__ == "__main__":
    sys.exit(principal())
