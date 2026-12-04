# Criterio de retirada del modelo

El modelo estima cada noche las emergencias de los 222 cantones para el día *t + 7*, y con eso se arman los turnos de la semana próxima. Este documento dice, antes de que pase algo, cuándo se revisa, cuándo se reentrena (ajustar) y cuándo se apaga (retirar).

Las condiciones de desempeño se calculan con `python -m monitoreo.criterio_retirada <hoy>`. Las de deriva y de sistema se leen en el servicio (`GET /deriva`, `GET /metricas`) y en `python -m monitoreo.desempeno`. Cada umbral se eligió con las 52 semanas completas del período de prueba (agosto de 2025 a agosto de 2026), para que en un año normal casi no salte.

## Qué reemplaza al modelo si se apaga

**La línea base del PSet 3, "igual que hoy":** cada cantón planifica el día *t + 7* con las emergencias que tuvo el día *t*. No necesita modelo ni servicio, solo la carga diaria de emergencias, y es lo que se hacía antes.

Lo que pierde quien planifica mientras tanto, medido en las 52 semanas de prueba:

| | Con el modelo | Con la línea base |
|---|---|---|
| Costo asimétrico (3 × faltante + 1 × sobrante) | 11.77 | 13.56 |
| Emergencias sin recurso previsto, por semana | 4831 | 5272 (**441 más**) |
| Asignaciones que sobran, por semana | 3797 | 5262 (**1465 más**) |

Apagar el modelo tiene un precio: unas 441 emergencias más por semana quedan por encima de lo planificado. Por eso se retira solo cuando el modelo es **peor que la línea base**, no solo peor que antes.

## Las condiciones

| # | Respuesta | Métrica (de dónde sale) | Umbral | Períodos seguidos | Por qué ese número | Riesgo |
|---|---|---|---|---|---|---|
| 1 | **Revisar** | Lote incompleto, errores de servidor o versión distinta de la de `produccion` (`desempeno.py`, `/metricas`, `/salud`) | Menos de 222 predicciones en la noche, más de 0 errores 5xx, o versión distinta | **1 noche** | Un cantón sin estimación es un cantón sin plan. Se puede volver a correr el lote esa misma noche, así que no hay razón para esperar | Operativo |
| 2 | **Revisar** | PSI semanal de `log_media_mismo_dia`, `log_media_prev_28d` y `log_lag_1d` (`/deriva`, ventana de 1554 predicciones) | Alguno sobre **0.03** | **1 semana** | Revisar es barato: mirar la carga de datos. En 52 semanas normales saltó 1 vez (la del 18 de mayo de 2026), y detecta 98 % de las semanas con 20 % más emergencias en el país (Semana 14) | Operativo |
| 3 | **Ajustar** (reentrenar) | Costo asimétrico semanal del modelo (`criterio_retirada.py`, verdad a 7 días) | Sobre **1.3 × 11.77 = 15.30** | **2 semanas** | Con 1.2 × y 2 semanas habría saltado 3 veces en un año normal (diciembre y mayo son semanas caras para cualquier modelo). Con 1.3 × y 2 semanas, 1 vez (mayo de 2026). Detecta el 98 % de las semanas con un cambio de registro de 25 % | Operativo |
| 4 | **Retirar** | Costo del modelo contra el de la línea base en las mismas semanas (`criterio_retirada.py`) | Modelo **más de 10 % más caro** que la línea base | **2 semanas** | Es la única condición en que apagar mejora algo. En 52 semanas normales no saltó nunca (el modelo cuesta en promedio 0.88 veces la línea base). Con 1 semana, o con "más caro" a secas, habría saltado en semanas sueltas (9 semanas con razón > 1, 2 pares seguidos) | Operativo |
| 5 | **Ajustar**, con prioridad | **Grupo:** fracción de las emergencias reales de la **Amazonía** que quedaron sin recurso previsto (`criterio_retirada.py`) | Sobre **20 %** | **2 semanas** | En prueba, la Amazonía tuvo entre 8.2 % y 18.7 % cada semana (mediana 14.3 %). 20 % no saltó nunca, y salta en el 98 % de las semanas si cambia el registro solo en la Amazonía, un caso que la condición 3 ve en 6 % | Ético |

**Mínimo de casos para la condición 5:** 2000 emergencias reales de la Amazonía en la semana. En prueba tuvo entre 3430 y 4196, así que una semana completa siempre se juzga. Una semana incompleta, no (con la verdad de 2 días hay unas 500).

**Orden y excepciones:**
- Retirar pesa más que ajustar, y ajustar más que mantener.
- Una semana se juzga solo cuando se conoce la verdad de sus 7 noches (su domingo + 7 días). Antes, "esperar".
- **La condición 4 no se aplica si la condición 2 está encendida por `log_lag_1d`.** Con una carga incompleta, el modelo empeora y la línea base no: retirar respondería a un problema de datos que se arregla volviendo a cargar.

## El grupo: la Amazonía

Un error del modelo no cae igual en todos lados. Quedarse corto en Quito significa que la ciudad reasigna entre sus muchas unidades. Quedarse corto en un cantón amazónico significa una emergencia sin unidad prevista en un lugar donde la más cercana puede estar a horas. En prueba, con 42 cantones de la Amazonía:

| Región | Cantones | Emergencias sin recurso previsto | Costo del modelo | Costo de la línea base |
|---|---|---|---|---|
| Amazonía | 42 | **14.3 %** | 6.60 | 7.68 |
| Costa | 86 | 7.6 % | 13.24 | 14.87 |
| Sierra | 91 | 7.0 % | 12.98 | 15.28 |
| Insular | 3 | 14.9 % | 5.35 | 6.43 |

El costo promedio de la Amazonía es bajo porque sus cantones tienen pocas emergencias. Pero de esas pocas, el doble queda sin recurso previsto: el modelo aprende sobre todo de los cantones grandes, y en los chicos se queda corto en proporción. Por eso la métrica del grupo es una fracción de sus emergencias, no el costo.

- **Por qué una condición ética:** quien sufre el error es una persona en un cantón con menos recursos para compensarlo, y no tiene a quién reclamarle por un turno que no se planificó. Nadie va a ver ese error en el costo nacional, dominado por Quito y Guayaquil (24 % del error absoluto).
- **Insular (Galápagos):** también tiene 14.9 %, pero son 3 cantones y unas 21 cantón-días por semana, muy pocos casos para juzgar una semana. Se revisa por trimestre, a mano.
- **La brecha de base** (14 % contra 7 %) ya existe hoy, con el modelo funcionando bien. La condición 5 vigila que no empeore. La brecha en sí se lleva a la revisión trimestral del modelo: ¿un modelo por región o un margen para la Amazonía?

## Quién decide y quién se entera

| Respuesta | Decide | Se entera |
|---|---|---|
| Revisar | Quien mantiene el modelo (equipo de datos), el mismo día | Nadie más, salvo que el problema dure: si el lote no se pudo recuperar esa noche, la jefatura de planificación, para que esos cantones planifiquen con la línea base |
| Ajustar | Equipo de datos: reentrena con datos recientes y promueve solo si la versión nueva cumple el criterio de abajo | La jefatura de planificación, con una línea: qué cambió y qué versión entra. Si fue la condición 5, también la coordinación zonal de la Amazonía |
| Retirar | **La jefatura de planificación**, con la recomendación del equipo de datos. Apagar cambia cómo se arman los turnos de todos los cantones | Coordinadores zonales de los 222 cantones (desde cuándo planifican con la línea base), y quien responde por el servicio. El lote se detiene, y `/salud` y la tabla de la noche dicen que no hay modelo en producción |

## Qué tiene que cumplir una versión nueva para volver

1. Entrenada con datos que incluyan las semanas del problema, y registrada en `emergencias-cantones` con su corrida.
2. En una validación temporal sobre las últimas 8 semanas, **más barata que la línea base** (costo asimétrico) y sin empeorar el MAE de la versión anterior.
3. **Amazonía bajo el 20 %** de emergencias sin recurso previsto en esas mismas semanas.
4. **Dos semanas en sombra:** el lote corre y se registra, pero se planifica con la línea base. Vuelve a `produccion` solo si en esas dos semanas cumple las condiciones 3, 4 y 5.

## Lo que este criterio no ve

- **Un cantón solo.** Si un cantón chico de la Costa tiene un brote (dengue, inundación local) y el modelo se queda corto solo ahí, el costo nacional no se mueve, la Amazonía tampoco y el PSI semanal tampoco. Nadie se entera hasta que el cantón reclama.
- **Los feriados.** Las semanas de feriado son caras para cualquier modelo (la de Navidad costó 26.73), y los umbrales están puestos para no saltar en ellas. Si el modelo empeora justo en los feriados, se confunde con lo normal.
- **Un deterioro lento.** Si el costo sube un poco cada semana, de 11.8 a 15 en seis meses, ninguna condición se cumple dos semanas seguidas hasta pasar 15.30. Para eso está la revisión trimestral, que compara la tendencia y no la semana.
- **Lo que llega tarde.** Las condiciones 3, 4 y 5 necesitan la verdad, y la verdad tarda 7 días. Entre que el modelo empieza a fallar y que una condición se cumple pasan al menos dos semanas más una de espera: tres semanas de turnos planificados con un modelo malo.

## Con los datos del monitoreo de las Semanas 13 y 14

`python -m monitoreo.criterio_retirada 2026-09-01` sobre las 4 semanas simuladas (versión 1 y después versión 2):

| Semana | Versión | Costo | Costo línea base | Amazonía sin recurso | Decisión |
|---|---|---|---|---|---|
| 2026-07-27 | 1 | 14.52 | 16.35 | 14.4 % | mantener |
| 2026-08-03 | 1 | 13.30 | 11.64 | 16.0 % | mantener |
| 2026-08-10 | 2 | 11.75 | 11.32 | 14.5 % | mantener |
| 2026-08-17 | 2 | 11.09 | 13.12 | 15.1 % | mantener |

Ninguna condición se cumplió completa. La condición 4 se cumplió **una semana**: el 3 de agosto la versión 1 costó 13.30, 1.14 veces la línea base. Si la versión 2 no la hubiera reemplazado el 10, y esa semana se hubiera repetido, se habría retirado. La condición 2 se habría cumplido una vez en el año de prueba (18 de mayo de 2026, PSI 0.038): una revisión que no habría encontrado nada.
