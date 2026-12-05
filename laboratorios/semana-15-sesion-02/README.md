# Semana 15, Sesión 2: Laboratorio Integrador II

> Objetivo: aplicar de forma integrada los temas de modelado, despliegue, monitoreo y comunicación del curso.

**Sin lectura nueva.**

## El caso

Dos hoteles en Portugal, uno de ciudad y uno de playa. Cada lunes, el área de ingresos decide qué habitaciones de las llegadas de esa semana vuelve a vender, apostando a que esas reservas se van a cancelar. Las dos formas de equivocarse no cuestan lo mismo:

| Error | Qué pasa | Costo |
|---|---|---|
| Se sobrevende y el huésped llega | Hay que alojarlo en otro hotel | 200 euros |
| No se sobrevende y la reserva se cancela | La habitación queda vacía | 100 euros |

Tu trabajo: un modelo que estime la probabilidad de cancelación de cada reserva, puesto a correr cada lunes, vigilado mes a mes y explicado al stakeholder del negocio.

## Los datos

[`starter/reservas_hotel.parquet`](./starter/reservas_hotel.parquet): 119 208 reservas con llegada entre el 1 de julio de 2015 y el 31 de agosto de 2017, de [Hotel booking demand](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand) (Kaggle). Las publicaron Nuno Antonio, Ana de Almeida y Luís Nunes en [*Data in Brief*, 22 (2019), 41-49](https://doi.org/10.1016/j.dib.2018.11.126), con licencia CC BY 4.0. La descripción de cada columna está en la página de Kaggle; el objetivo es `is_canceled`.

El archivo ya está limpio: la fecha de llegada viene armada en `arrival_date`, el texto `"NULL"` de `country`, `agent` y `company` es un nulo, y se quitaron 180 reservas sin huéspedes y 2 con una tarifa imposible. Las filas idénticas se conservan: el dataset no trae identificador (`id_reserva` es el número de fila del original), y los autores dicen que cada fila es una reserva.

## Cómo se trabaja

Todo corre desde la carpeta `starter/`, con MLflow en el puerto 5050:

```
cd laboratorios/semana-15-sesion-02/starter
```

Son seis etapas. En cada una completas los `TODO` del archivo que dice la tabla, corres el script y después `python comprobar.py`. Pasas a la siguiente etapa cuando la tuya dice `OK`: cada script lee lo que dejó el anterior. Los scripts corren sin resolver; la salida de la primera corrida es parte del laboratorio.

| Etapa | Integra | Archivos | `TODO` |
|---|---|---|---|
| 1. El warehouse | Semanas 5 y 11 | `cargar.py` | 1 y 2 |
| 2. Entrenar y elegir | Semanas 9 a 11 | `entrenar.py`, `hotel.py` | 3 a 5 |
| 3. Registrar | Semanas 11 y 13 | `registrar.py` | 6 y 7 |
| 4. Puntuar la semana | Semana 12 | `puntuar_semana.py`, `test_puntuar_semana.py` | 8 a 10 |
| 5. Monitorear y decidir | Semanas 13 a 15 | `monitorear.py` | 11, y dos pasos sin `TODO` |
| 6. Comunicar | Semana 14 | este README | |

`hotel.py` es lo que comparten todas las etapas: las columnas del modelo, la preparación, los costos y `leer(periodo)`, que trae un período desde DuckDB.

## Etapa 1: el warehouse

`cargar.py` crea `hotel.duckdb` con la tabla `reservas` y la vista `reservas_modelo`, que agrega el período de cada reserva: entrenamiento hasta 2016, validación de enero a abril de 2017 y producción de mayo a agosto de 2017. El período de producción hace de "el futuro": el modelo no lo ve hasta la Etapa 5.

```
python cargar.py
```

- [x] Corrí `cargar.py` sin resolver y leí el período provisional.
- [x] TODO 1: el período sale de `arrival_date`.
- [x] TODO 2: el resumen por período muestra reservas, tasa de cancelación y fechas.
- [x] `comprobar.py` dice `Etapa 1: OK`.

**Respuesta 1 (TODO 1 y 2):** con el período provisional, ¿desde qué fecha empezaba la validación? Si el modelo se usa por primera vez en enero de 2017, ¿qué sabría al entrenar que ese día todavía no existe?

Con el período provisional, la validación empezaba el **1 de julio de 2015**, el mismo día que el entrenamiento: era una de cada cinco reservas (`id_reserva % 5 = 0`) de todas las fechas, elegida por número de fila y no por fecha, mezclada con las del entrenamiento. Y el entrenamiento llegaba hasta el **30 de abril de 2017**.

Si el modelo se usa por primera vez en enero de 2017, al entrenar sabría lo que pasó con las reservas que llegan de enero a abril de 2017: cuáles se cancelaron. Ese día todavía no existen. Además, la validación tenía reservas del mismo día que las del entrenamiento, y por eso medía un modelo que ya conocía esas semanas: un costo optimista. Con el período por fecha de llegada, el modelo aprende hasta 2016 y se juzga con lo que viene después:

| Período | Reservas | Tasa de cancelación | Desde | Hasta |
|---|---|---|---|---|
| entrenamiento | 78 589 | 0.362 | 2015-07-01 | 2016-12-31 |
| validación | 18 442 | 0.365 | 2017-01-01 | 2017-04-30 |
| producción | 22 177 | 0.406 | 2017-05-01 | 2017-08-31 |

## Etapa 2: entrenar y elegir

`entrenar.py` entrena una regresión logística (la línea base) y un bosque aleatorio, elige el umbral de cada uno por costo en validación y deja las dos corridas en el experimento `cancelaciones-hotel` de MLflow.

```
python entrenar.py
```

- [x] TODO 3: `mejor_umbral` devuelve el umbral de menor costo.
- [x] TODO 4: cada corrida guarda sus métricas y el pipeline como artefacto `modelo`.
- [x] Corrí `entrenar.py` y leí el costo de los dos modelos.
- [x] TODO 5 (`hotel.py`): quité la columna que no se conoce al puntuar, y volví a correr `entrenar.py`.
- [x] `comprobar.py` dice `Etapa 2: OK`.

**Respuesta 2 (antes del TODO 5):** costo 0 y recall 1.0 en los dos modelos. ¿Qué columna lo explica? ¿Qué día se conoce su valor?

**`reservation_status`.** Es el resultado mismo: `Canceled` y `No-Show` son siempre `is_canceled = 1`, y `Check-Out` es siempre 0 (en las 119 208 reservas, sin excepción). El modelo no predice nada, lee la respuesta.

Su valor se conoce en `reservation_status_date`, cuando la reserva ya terminó: el día en que se canceló, el día de la llegada en casi todos los no-show (el huésped no se presentó), o el día en que el huésped se fue (de 0 a 69 días después de la llegada). El lunes, cuando se puntúan las llegadas de la semana, ninguna de esas reservas tiene todavía su estado final.

**Respuesta 3 (después del TODO 5):** ¿qué modelo gana, con qué umbral y qué costo? ¿Cuánto ahorra, en euros y en porcentaje, frente a no sobrevender nunca?

Gana el **bosque aleatorio, con umbral 0.45: 422 400 euros** de errores en validación (enero a abril de 2017), con recall 0.6155 y precisión 0.8354. La regresión logística, con umbral 0.55, cuesta 444 600.

No sobrevender nunca cuesta 673 600 euros: las 6736 cancelaciones de validación quedan como habitaciones vacías. El bosque **ahorra 251 200 euros, el 37.3 %**. Como equivocarse al sobrevender cuesta el doble (200 contra 100 euros), con probabilidades exactas convendría sobrevender solo desde 2/3. El umbral elegido es 0.45 porque el bosque subestima la probabilidad en la zona media: las reservas a las que da entre 0.45 y 0.55 cancelan en realidad el 68 %. Por eso el umbral se elige con el costo en validación y no con la cuenta teórica. Además, el costo cambia poco cerca del mínimo (423 400 con 0.5, 425 500 con 0.55).

## Etapa 3: registrar

`registrar.py` toma la corrida más barata de la última ejecución de `entrenar.py`, la registra como una versión nueva de `cancelaciones-hotel` con su umbral como etiqueta y le pone el alias `produccion`.

```
python registrar.py
```

- [x] TODO 6: las corridas quedan ordenadas por `metrics.costo_validacion`.
- [x] TODO 7: la versión nueva tiene el alias `produccion`.
- [x] Vi la versión, su etiqueta `umbral` y su corrida en la pestaña **Models** de MLflow.
- [x] `comprobar.py` dice `Etapa 3: OK`.

**Respuesta 4:** en MLflow, el experimento tiene también las corridas con costo 0. ¿Por qué `registrar.py` no eligió una de ellas? Si alguien pregunta dentro de un mes con qué columnas se entrenó el modelo de `produccion`, ¿dónde lo ves?

Porque `registrar.py` elige solo entre las corridas de la **última ejecución** (el `params.ejecucion` más reciente). Las corridas con costo 0 son de una ejecución anterior, entrenada con `reservation_status`. Además, su costo 0 no se puede conseguir el lunes: ese costo sale de una columna que no existe al puntuar.

Las columnas se ven en el registro. En **Models → cancelaciones-hotel →** la versión con el alias `produccion` (con su etiqueta `umbral = 0.45`) está el enlace a la corrida que la generó. En esa corrida, el parámetro **`columnas`** lista las 22 con que se entrenó, sin `reservation_status`. No hace falta acordarse ni abrir el código: la versión apunta a su corrida, y la corrida guarda los parámetros, las métricas y el modelo.

## Etapa 4: puntuar la semana

`puntuar_semana.py` carga la versión `produccion` y su umbral desde el registro, trae de DuckDB las llegadas de la semana y escribe `semana_<lunes>.csv`, con la versión que puntuó cada reserva.

```
python puntuar_semana.py 2017-08-07
pytest -v
```

- [x] TODO 8: la consulta trae las llegadas del lunes al domingo.
- [x] TODO 9: `puntuar` devuelve las cinco columnas del docstring.
- [x] TODO 10: `test_sobrevender_sigue_al_umbral` tiene sus `assert`, y `pytest -v` pasa.
- [x] `comprobar.py` dice `Etapa 4: OK`.

**Respuesta 5:** ¿cuántas llegadas tiene la semana del 7 de agosto y cuántas se sobrevenden? Esta decisión se toma en lote, el lunes. ¿Qué tendría que pasar en el hotel para que hiciera falta puntuar cada reserva en línea, al momento de hacerla?

La semana del 7 al 13 de agosto tiene **1089 llegadas**, y se sobrevenden **260** (23.9 %), con umbral 0.45.

El lote alcanza porque la decisión es una vez por semana y sobre reservas que ya existen. Haría falta puntuar en línea si la decisión se tomara al momento de reservar. Por ejemplo:
- si el hotel quisiera cambiar el precio o pedir un depósito según el riesgo de cancelación;
- si quisiera sobrevender en el momento, cuando llega una reserva nueva y el hotel está lleno.

También lo pedirían las reservas de última hora. En esa semana, 61 de las 1089 llegadas se reservaron **después** del lunes. El lunes no existían, así que en la vida real no las puntúa el lote, aunque aquí estén porque los datos son históricos. Si esas reservas fueran muchas, haría falta puntuarlas en línea al reservar.

**Respuesta 6 (TODO 10):** antes de escribir los `assert`, ¿qué decía `pytest` de `test_sobrevender_sigue_al_umbral`? ¿Por qué eso no prueba nada?

Decía **`PASSED`** (3 passed). Una prueba sin `assert` solo comprueba que `puntuar` no lanza un error. Pasaría igual si `sobrevender` fuera siempre `False`, como en el starter, o si estuviera al revés.

Con los dos `assert` sí prueba algo. Lo comprobé cambiando `probabilidad >= umbral` por `probabilidad < umbral` en `puntuar`: `test_sobrevender_sigue_al_umbral` falla, y vuelve a pasar con la versión correcta.

## Etapa 5: monitorear y decidir

`monitorear.py` puntúa las reservas de mayo a agosto de 2017 con la versión `produccion` y arma, mes por mes, el recall, el costo con y sin modelo, el PSI de `lead_time` contra el entrenamiento y una decisión. Después, la tasa de reubicación de los huéspedes de Portugal y del resto. El criterio está en las constantes del principio del archivo.

```
python monitorear.py
```

- [x] TODO 11: `psi`, la misma función de la Semana 14, Sesión 1.
- [x] `con_decision`, sin `TODO`: sigue el docstring.
- [x] `reubicados_por_grupo`, sin `TODO`: sigue el docstring.
- [x] `comprobar.py` dice `Etapa 5: OK`.

**Respuesta 7:** ¿qué meses dicen `ajustar`, y por cuál de las dos condiciones cada uno? ¿Algún mes dice `retirar`? ¿Qué significa eso en euros?

| Mes | Recall | PSI `lead_time` | Costo con modelo | Costo sin modelo | Ahorro | Decisión |
|---|---|---|---|---|---|---|
| 2017-05 | 0.630 | 0.162 | 150 500 | 276 200 | 125 700 (45.5 %) | mantener |
| 2017-06 | 0.633 | 0.234 | 144 600 | 243 800 | 99 200 (40.7 %) | mantener |
| 2017-07 | 0.509 | 0.308 | 165 400 | 198 400 | 33 000 (16.6 %) | **ajustar** |
| 2017-08 | 0.471 | 0.227 | 148 500 | 181 400 | 32 900 (18.1 %) | **ajustar** |

- **Julio dice `ajustar` por las dos condiciones:** el PSI de `lead_time` (0.308) pasa 0.25, y el recall (0.509) queda bajo 0.85 × 0.6155 = 0.523.
- **Agosto dice `ajustar` solo por el recall** (0.471): su PSI (0.227) no pasa 0.25.
- **Ningún mes dice `retirar`:** en los cuatro meses el modelo cuesta menos que no sobrevender. En total cuesta 609 000 euros contra 899 800: ahorra **290 800 euros (32.3 %)**.

Pero el ahorro se cayó. En mayo eran 125 700 euros al mes, y en julio y agosto unos 33 000: el modelo deja escapar más cancelaciones (recall de 0.63 a 0.47), y en julio reubicó a 340 huéspedes, el máximo de los cuatro meses. Retirarlo costaría unos 33 000 euros al mes. Por eso la respuesta es reentrenarlo, no apagarlo.

**Respuesta 8:** el PSI compara cada mes contra todo el entrenamiento, que incluye eneros y febreros. ¿El PSI de julio mide deriva, o mide el verano? ¿Contra qué referencia compararías julio de 2017?

Mide sobre todo **el verano**. La referencia es todo el entrenamiento, con una mediana de `lead_time` de 65 días, y en verano se reserva con más anticipación: julio de 2017 tiene mediana de 148 días. Un verano normal ya da un PSI alto contra esa referencia. **Julio de 2016**, que está dentro del mismo entrenamiento, da 0.234 (y enero de 2016, 1.32).

Lo compararía contra **el mismo mes del año anterior, julio de 2016**:

| Mes de 2017 | PSI contra todo el entrenamiento | PSI contra el mismo mes de 2016 |
|---|---|---|
| mayo | 0.162 | 0.085 |
| junio | 0.234 | 0.113 |
| julio | **0.308** | **0.096** |
| agosto | 0.227 | 0.025 |

Contra julio de 2016, julio de 2017 queda en 0.096, lejos de 0.25. Las reservas llegan con algo más de anticipación (mediana de 148 días contra 118), pero no es deriva. La alerta de PSI de julio es la estación. En cambio, la caída del recall de julio y agosto sí es un cambio real. Una parte viene de las reservas de Portugal, que cancelaron mucho menos que antes (respuesta 9).

**Respuesta 9:** ¿qué meses salen para revisar? De cada 100 huéspedes de Portugal que llegaron en julio, ¿a cuántos se reubicó? ¿Y del resto? `country` es una columna del modelo: ¿la dejarías? ¿Qué necesitas saber para decidirlo, y quién decide?

Salen para revisar **julio y agosto**.

- **Julio:** de cada 100 huéspedes de Portugal que llegaron, se reubicó a **16** (95 de 578). Del resto, a **9** (245 de 2748). Es 1.8 veces más.
- **Agosto:** 14.6 contra 6.6, 2.2 veces más.
- **Mayo y junio no salen:** Portugal estaba en 6.2 y 6.1, por debajo del resto (6.9 y 9.2).

Por qué pasa: en el entrenamiento cancelaba el 56 % de las reservas de Portugal y el 20 % del resto, y el modelo aprendió que `country = PRT` es cancelación. En el verano de 2017 las reservas de Portugal cancelaron menos (72 % en mayo, 54 % en julio, 45 % en agosto), pero el modelo siguió dándoles una probabilidad alta. Los portugueses que sí llegaron pagaron ese error.

**¿La dejaría?** No la quitaría sin estos números. Probé el mismo bosque sin `country`:
- **Más caro:** 437 400 euros en validación, 15 000 más, y 647 200 de mayo a agosto, 38 200 más.
- **Reubica a menos portugueses:** a menos de 3 de cada 100, contra 7 a 9 del resto.

Para decidirlo necesito saber:
- **Si la ley y la política del hotel** permiten tratar distinto a un huésped por su país.
- **Qué hay detrás del país:** si es la nacionalidad o el canal. En el entrenamiento, el 54 % de las reservas de Portugal venía de grupos u operadores (`Groups`, `Offline TA/TO`), contra el 30 % del resto, y los grupos de Portugal cancelaban el 84 %. Pero aun en el mismo canal Portugal cancelaba más (en `Online TA`, 46 % contra 30 %): el canal explica una parte, no todo.
- **Cuánto cuesta una reubicación además de los 200 euros:** la queja y la reseña.

**Decide la gerencia del hotel**, con el área de ingresos y quien responde por el trato a los clientes. El equipo de datos pone los números: cuánto cuesta quitar `country` y cuánto cuesta dejarla en reubicaciones de un grupo.

## Etapa 6: comunicar

Con los números de `monitoreo.csv` y `reubicados.csv`, escribe lo que le dirías el 1 de septiembre de 2017 a la gerencia del hotel, que decide si el modelo sigue.

**El título (la conclusión, en una oración):**

**El modelo de cancelaciones ahorró 290 800 euros de mayo a agosto, pero desde julio ahorra la cuarta parte de lo que ahorraba en mayo y reubica casi el doble a los huéspedes de Portugal: hay que reentrenarlo este mes, no apagarlo.**

**El número que la sostiene, en euros, con su supuesto:**

**290 800 euros en cuatro meses (32 %):** los errores costaron 609 000 euros sobrevendiendo con el modelo, contra 899 800 sin sobrevender ninguna habitación.

Supuestos:
- cada huésped reubicado cuesta 200 euros, y cada habitación cancelada que queda vacía, 100;
- toda habitación sobrevendida se habría vuelto a vender;
- la alternativa es no sobrevender nada.

El ahorro bajó de 125 700 euros en mayo a unos 33 000 en julio y en agosto.

**La limitación que tienen que conocer:**

El modelo aprendió con reservas hasta diciembre de 2016, y los huéspedes cambiaron.

- **Cancelaciones que se escapan:** en agosto detecta 47 de cada 100, contra 62 de cada 100 cuando se aprobó.
- **Portugal:** las reservas de Portugal cancelan menos que antes, pero el modelo las sigue viendo como de alto riesgo. En julio se reubicó a 16 de cada 100 huéspedes portugueses que llegaron, contra 9 de cada 100 del resto.
- **Los números llegan tarde:** las cifras de un mes se conocen recién cuando termina, porque hasta la llegada no se sabe quién cancela.

**El pedido (qué decisión necesitas de ellos):**

Dos decisiones:

1. **Aprobar que el modelo siga en septiembre mientras se reentrena** con las reservas hasta agosto de 2017. La versión nueva entra solo si en validación cuesta menos que la actual y no reubica más a un grupo que al resto.
2. **Decidir si el modelo puede usar el país de origen del huésped.** Sin el país, cuesta unos 38 000 euros más en cuatro meses, pero deja de reubicar de más a los huéspedes de Portugal. Es una decisión de la gerencia, con quien responde por el trato a los clientes; nosotros llevamos los números de las dos opciones.

## Checklist final

- [x] `python comprobar.py` dice `OK` en las cinco etapas.
- [x] `pytest -v` pasa.
- [x] Las nueve respuestas y la Etapa 6 están escritas, con sus números.
- [x] Hiciste commit y push de `starter/` y de este README a tu fork (`hotel.duckdb` y el registro de MLflow no se suben).

**Si terminas antes:** agrega `assigned_room_type` a `CATEGORICAS`, vuelve a correr `entrenar.py` y compara el costo. ¿Cuándo se conoce el tipo de habitación asignada? ¿La usarías para puntuar la semana?

Con `assigned_room_type` en `CATEGORICAS`, el bosque cuesta **419 900 euros** en validación (umbral 0.55), contra 422 400 sin ella: **2 500 euros menos (0.6 %)**. Lo corrí aparte, sin MLflow, para no dejar una ejecución nueva en el experimento.

El tipo de habitación asignada se conoce cuando el hotel asigna la habitación, y la asignación definitiva es **en el check-in**, cuando el huésped ya llegó. Es la misma trampa que `reservation_status`, en pequeño. Entre los huéspedes que llegaron, el 18.7 % tiene una habitación asignada distinta de la reservada. Entre las reservas canceladas, solo el 1.8 %: una habitación cambiada casi siempre significa que el huésped llegó.

**No la usaría para puntuar la semana.** El lunes no se sabe qué habitación tendrá al final cada llegada de la semana: el dato que ve el modelo al entrenar (el definitivo) no es el que tendría al puntuar. Esos 2 500 euros son una fuga pequeña, no una mejora del modelo.
