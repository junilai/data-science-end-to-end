"""El criterio de retirada del modelo, en codigo: aplica, semana por semana,
las condiciones de docs/criterio_retirada.md al registro de predicciones
unido con la verdad.

Desde psets/proyecto/:

    python -m monitoreo.criterio_retirada 2026-09-01

La fecha es "hoy". Una semana se juzga solo cuando se conoce la verdad de
sus 7 noches (su domingo + 7 dias anterior a hoy); antes, "esperar".
Las condiciones de deriva y de sistema (GET /deriva, GET /metricas y el lote
incompleto de monitoreo/desempeno.py) se leen en el servicio, no aqui.
"""

import sys
from datetime import date

import numpy as np
import pandas as pd

from monitoreo.desempeno import costo_asimetrico, leer_registro, leer_verdad, unir_con_verdad

COSTO_REFERENCIA = 11.767      # costo asimetrico de la version 2 en prueba

# El criterio. Cada numero esta justificado en docs/criterio_retirada.md con
# las 52 semanas del periodo de prueba.
VECES_AJUSTE = 1.3             # ajustar: costo sobre 1.3 x la referencia...
SEMANAS_AJUSTE = 2             # ...dos semanas seguidas
VECES_LINEA_BASE = 1.1         # retirar: el modelo cuesta 10% mas que la linea base...
SEMANAS_RETIRO = 2             # ...dos semanas seguidas
GRUPO = "Amazonía"             # el grupo donde un error cae sobre quien menos recursos tiene
UMBRAL_GRUPO = 0.20            # ajustar: mas de 20% de sus emergencias sin recurso previsto...
SEMANAS_GRUPO = 2              # ...dos semanas seguidas
MINIMO_GRUPO = 2000            # emergencias reales minimas del grupo en la semana para juzgarlo


def semanas(registro, verdad, hoy):
    """Por semana (de la fecha de la prediccion): el costo del modelo, el de
    la linea base "igual que hoy" (planificar con las emergencias del dia t),
    la fraccion de emergencias del GRUPO sin recurso previsto y si la semana
    ya se puede juzgar."""
    # Solo la verdad que ya se conoce hoy: las fechas objetivo anteriores a hoy.
    con_verdad = unir_con_verdad(registro, verdad, hoy)
    del_dia = verdad.rename(columns={"fecha_objetivo": "fecha", "emergencias_reales": "emergencias_del_dia"})
    con_verdad = con_verdad.merge(del_dia, on=["cod_canton", "fecha"], how="left")
    con_verdad["faltan"] = (con_verdad["emergencias_reales"] - con_verdad["emergencias_estimadas"]).clip(lower=0)

    filas = []
    for semana, grupo in con_verdad.groupby("semana"):
        domingo = pd.Timestamp(semana) + pd.Timedelta(days=6)
        del_grupo = grupo[grupo["region"] == GRUPO]
        reales_grupo = del_grupo["emergencias_reales"].sum()
        filas.append({
            "semana": semana,
            "version": ",".join(sorted(grupo["version_modelo"].unique())),
            "costo": round(costo_asimetrico(grupo["emergencias_reales"], grupo["emergencias_estimadas"]), 3),
            "costo_linea_base": round(costo_asimetrico(grupo["emergencias_reales"], grupo["emergencias_del_dia"]), 3),
            "emergencias_" + GRUPO: int(reales_grupo),
            "sin_recurso_" + GRUPO: round(del_grupo["faltan"].sum() / reales_grupo, 3) if reales_grupo else np.nan,
            "madura": domingo + pd.Timedelta(days=7) < pd.Timestamp(hoy),
        })
    return pd.DataFrame(filas).set_index("semana")


def seguidas(condicion, cantidad):
    """True en las semanas en que la condicion se cumplio `cantidad` semanas
    seguidas, contando la actual."""
    return condicion.astype(float).rolling(cantidad).min().fillna(0).astype(bool)


def decidir(tabla):
    tabla = tabla.copy()
    tabla["ajustar"] = seguidas(tabla["costo"] > VECES_AJUSTE * COSTO_REFERENCIA, SEMANAS_AJUSTE)
    tabla["retirar"] = seguidas(tabla["costo"] > VECES_LINEA_BASE * tabla["costo_linea_base"], SEMANAS_RETIRO)
    juzgable = tabla["emergencias_" + GRUPO] >= MINIMO_GRUPO
    tabla["ajustar_" + GRUPO] = seguidas(juzgable & (tabla["sin_recurso_" + GRUPO] > UMBRAL_GRUPO), SEMANAS_GRUPO)
    tabla["decision"] = np.where(tabla["retirar"], "retirar",
                                 np.where(tabla["ajustar"] | tabla["ajustar_" + GRUPO], "ajustar", "mantener"))
    tabla["decision"] = tabla["decision"].where(tabla["madura"], "esperar")
    return tabla


if __name__ == "__main__":
    hoy = sys.argv[1] if len(sys.argv) > 1 else date.today().isoformat()
    tabla = decidir(semanas(leer_registro(), leer_verdad(), hoy))
    print(f"Al {hoy} (referencia: costo {COSTO_REFERENCIA}; ajustar sobre {VECES_AJUSTE * COSTO_REFERENCIA:.2f}):")
    print(tabla.to_string())
