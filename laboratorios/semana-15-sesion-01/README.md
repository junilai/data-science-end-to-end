# Semana 15, Sesión 1: Ética operativa y criterios de retirada de modelos

> Objetivo de la sesión: argumentar bajo qué criterios operativos y éticos el modelo de tu proyecto, u otro caso real discutido en clase, debería ajustarse o retirarse de producción.

**Lectura previa de esta sesión:** ["AI Model Lifecycle Management: From Development to Decommissioning"](https://blog.cognitiveview.com/ai-model-lifecycle-management-from-development-to-decommissioning/), CognitiveView.

**Referencia de esta sesión:** *Designing Machine Learning Systems*, Cap. 11: The Human Side of Machine Learning.

## Requisitos antes de esta sesión

Nada nuevo que instalar. Los dos ejercicios usan los datos de noviembre de la Semana 13: los viajes con la tarifa estimada y la cobrada, y los pagos con sus contracargos.

## Antes de empezar

A partir de la lectura previa:

**¿En qué fases divide el artículo la vida de un modelo? ¿Qué dice sobre cuándo hay que retirarlo y qué hay que hacer al retirarlo?**

En cinco fases:

1. **Desarrollo y entrenamiento:** diseño del modelo, recolección de datos, entrenamiento y validación.
2. **Evaluación y pruebas:** comparación de desempeño, auditorías de sesgo y pruebas de explicabilidad.
3. **Despliegue y monitoreo:** integración, monitoreo en tiempo real y controles de gobernanza.
4. **Mantenimiento y mejora continua:** reentrenamiento, detección de deriva y actualizaciones por cumplimiento normativo.
5. **Retiro:** sacar el modelo de producción, con políticas de retención de datos y auditorías.

**Cuándo retirarlo:** cuando queda **obsoleto** o deja de **cumplir una norma**. No da otra razón.

**Qué hacer al retirarlo:**
- documentar por qué se retira;
- decidir qué datos se guardan y cuáles se borran, según las normas de protección de datos (GDPR, CCPA);
- conservar registros que demuestren a una auditoría que el modelo se gobernó bien.

Su ejemplo es un chatbot de una empresa de telecomunicaciones que se retira y archiva de forma segura las conversaciones y los registros. No habla de avisar a quienes usan el modelo ni de qué lo reemplaza.

**El artículo dice que un modelo se retira cuando queda obsoleto o deja de cumplir una norma. ¿Alcanza eso para decidir, un lunes cualquiera, si el modelo de tu proyecto se apaga?**

No. "Obsoleto" y "no cumple una norma" son razones, no criterios: no dicen con qué número, desde cuándo ni quién decide. El artículo no da ningún umbral ni métrica para retirar. Un lunes cualquiera, con el costo de la semana pasada en 14 y la Amazonía en 17 % de emergencias sin recurso previsto, "¿está obsoleto?" no tiene respuesta. Dos personas podrían decidir distinto con los mismos datos.

Para decidir hace falta lo que el artículo no da, y que mi criterio (`docs/criterio_retirada.md`) escribe antes de mirar los datos:

- **Una métrica que ya se mide:** el costo asimétrico semanal, contra el de la línea base.
- **Un umbral elegido con datos:** que en 52 semanas normales no haya saltado nunca.
- **Cuántas semanas seguidas:** dos, para no apagar por una semana rara como la de Navidad.
- **Qué reemplaza al modelo** y qué cuesta ese reemplazo: 441 emergencias más por semana sin recurso previsto.
- **Quién decide:** la jefatura de planificación.

Y una cosa que el artículo no menciona: **"obsoleto" no basta para apagar**. Si el reemplazo es peor que el modelo deteriorado, apagarlo empeora las cosas. En mi proyecto se retira solo cuando el modelo es más caro que la línea base.

## Pregunta de apertura

La sesión pasada te pregunté bajo qué condición apagarías el modelo de tu proyecto, y quién tendría que enterarse. Escribe tu respuesta de entonces, o la de hoy si cambió.

La de hoy, porque cambió. Antes habría dicho "si el error sube mucho", y eso no sirve: en Navidad el costo subió a 26.73 sin que el modelo estuviera mal, y si cambia cómo se registran las emergencias, la línea base falla igual que el modelo, así que apagarlo no ayuda.

**Lo apagaría si cuesta más de 1.1 veces lo que cuesta planificar con las emergencias del día (la línea base), dos semanas seguidas**, siempre que no sea un problema de carga de datos: si la alerta de deriva está encendida por `lag_1d`, primero se arregla la carga. En un año normal esa condición nunca se cumplió. Si el modelo empeora pero sigue siendo mejor que la línea base, no lo apago: lo reentreno.

**Quién tiene que enterarse:**
- **Decide** la jefatura de planificación, con la recomendación del equipo de datos.
- **Se enteran** los coordinadores zonales de los 222 cantones, para saber desde cuándo planifican con la línea base, y quien opera el servicio, para detener el lote.
- **Si el problema está en la Amazonía**, también su coordinación zonal, aunque solo haga falta ajustar: ahí un error cae sobre quien tiene menos recursos para compensarlo.

## Ejercicio 1: el criterio de la tarifa, en código

Carpeta: [`starter/ejercicio1/`](./starter/ejercicio1/). [`tarifas_noviembre.csv`](./starter/ejercicio1/tarifas_noviembre.csv) son los mismos 1156 viajes de la sesión pasada. [`criterio_retirada.py`](./starter/ejercicio1/criterio_retirada.py) aplica, semana por semana, un criterio escrito en las constantes del principio: cuándo se reentrena el modelo, cuándo se apaga y qué zonas hay que revisar. Los 4 `TODO`: el ajuste, el retiro, las zonas y la decisión.

```
python criterio_retirada.py
```

**Respuesta 1 (TODO 1 y 2):** el 47% de los pasajeros pagó más de 20% sobre lo estimado en la semana del 16 de noviembre. ¿Apagarías el modelo esa misma semana, o esperarías a la siguiente? ¿Qué pierdes en cada caso?

Esperaría a la siguiente, como dice el criterio (`SEMANAS_SEGUIDAS = 2`), pero **ajustando ya esa semana**. La semana del 16 el MAE (4.29) supera el umbral de ajuste (1.5 × 1.17 = 1.76), y el script dice `ajustar`: se reentrena con los viajes nuevos o se corrige la tarifa, sin apagar nada.

- **Si apago esa misma semana:** gano que nadie más ve una tarifa 20 % por debajo de lo que paga. Pierdo la tarifa estimada para todos los pasajeros, también para el 53 % que no pagaba más de 20 % sobre lo estimado y para los viajes de tarifa fija, que nunca fallaron (error ≈ 0.3). Y decido con una sola semana: si hubiera sido algo pasajero, apagué el servicio por nada.
- **Si espero a la siguiente:** confirmo que no es una semana rara (la del 23 vuelve a dar 46 %). Pierdo una semana más de pasajeros cobrados por encima de lo prometido: unos 239 viajes, casi la mitad con más de 20 % de diferencia, unos 4.2 dólares más cada uno.

El criterio separa las dos cosas: con una semana mala se ajusta, y se apaga si el daño se sostiene dos semanas.

**Respuesta 2 (TODO 3):** antes del aumento del 16 de noviembre, el modelo parecía funcionar: solo 4.4% de los pasajeros pagaba más de 20% sobre lo estimado. ¿Crees que eso vale igual para todas las zonas de origen? ¿Cuál esperas que esté peor, y por qué?

No. Esperaba que estuvieran peor las zonas con **menos viajes en el entrenamiento** y con **más variedad de trayectos**, porque el modelo las aprende peor. En `viajes_features.csv`, con el que se entrenó el modelo, Midtown tiene 895 viajes; Harlem y Queens, menos de 200.

El script marcó **Harlem**: **10.3 %** de sus 39 viajes pagó más de 20 % sobre lo estimado, contra 4.4 % del total, más del doble. Es la zona con el MAE más alto antes del cambio (1.76, contra 1.30 de Midtown) y con el mayor sesgo: el modelo le estima en promedio **0.71 dólares menos** de lo que se cobra. Queens también tiene pocos viajes (191), pero el modelo le estima de más (sesgo −0.40), así que nadie paga más de lo prometido. JFK Airport queda en 0 %, porque el 81 % de sus viajes tiene tarifa fija. El "4.4 %" del total escondía que en Harlem le fallaba al doble de pasajeros. Además, con 39 viajes Harlem apenas pasa el mínimo de 30 para juzgarla.

**Respuesta 3 (TODO 4):** la tabla final dice `ajustar` en la semana del 16 y `retirar` en la del 23. ¿Qué tiene que pasar el día que el script dice `retirar`? ¿Qué ve el pasajero en la app a partir de ese momento?

```
            viajes    mae  pagan_20_mas  ajustar  retirar  decision
2026-11-02     291  1.179         0.027    False    False  mantener
2026-11-09     318  1.340         0.060    False    False  mantener
2026-11-16     308  4.292         0.471     True    False   ajustar
2026-11-23     239  4.304         0.464     True     True   retirar
```

Ese día:
1. Alguien con autoridad (la gerente de operaciones, con la recomendación del equipo de datos) confirma la decisión. El script recomienda, no apaga solo.
2. Se apaga la ruta del modelo: el servicio deja de servir la versión 1 y `/salud` lo dice.
3. Se activa el reemplazo que se decidió antes: la tarifa por fórmula del taxímetro con la tarifa oficial nueva, o un rango.
4. Se avisa a soporte al cliente y se revisan los cobros de las dos semanas para atender reclamos.
5. Queda escrito qué versión se retiró, por qué y con qué números.

El modelo vuelve solo con una versión entrenada después del aumento que pase la validación.

**El pasajero** ya no ve una tarifa calculada por el modelo. Ve el reemplazo, con su limitación dicha: por ejemplo, "tarifa aproximada según distancia, el monto final lo marca el taxímetro", o un rango (entre 18 y 24 dólares) en lugar de un número exacto. La tarifa fija del aeropuerto sigue igual, porque no depende del modelo. Ve menos precisión, pero no una promesa que se rompe en casi la mitad de los viajes.

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

_(tu voto)_

**Tu razonamiento:**

_(tu respuesta)_

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

_(tu respuesta)_

## Ejercicio 2: el criterio del fraude

Solo o en pareja. Carpeta: [`starter/ejercicio2/`](./starter/ejercicio2/). Los pagos de noviembre de la Semana 13, con un archivo nuevo, [`tarjetas.csv`](./starter/ejercicio2/tarjetas.csv), que dice si cada tarjeta es nacional o extranjera. Hoy es 14 de diciembre. [`criterio_fraude.py`](./starter/ejercicio2/criterio_fraude.py) tiene los mismos pasos del Ejercicio 1, con el recall en vez del MAE, el costo semanal de la Semana 14 en vez de los pasajeros que pagan de más, y el origen de la tarjeta en vez de la zona. Los pasos 1 a 3 tienen `TODO`. Los pasos 4 (la decisión) y 5 (nuevo: las semanas que todavía no se pueden juzgar) solo tienen un comentario. Resuelve y corre `python comprobar.py` hasta que los cinco pasos digan `OK`; después, `python criterio_fraude.py`.

**Respuesta 1:** ¿qué decisión te dio la semana del 23 de noviembre? ¿Por qué el script no la juzga todavía, si su recall ya está calculado?

**`esperar`.** Su recall calculado (0.394) y su costo (1717) cumplirían `ajustar`, pero la semana no está madura: su domingo es el 29 de noviembre y los fraudes tardan hasta 21 días en confirmarse, así que el último puede llegar el **20 de diciembre**. Al 14 de diciembre hay 66 fraudes confirmados de esa semana, y al final serán 82. Los que faltan son los que se reclamaron más tarde, y nada garantiza que el modelo los haya detectado en la misma proporción. El recall y el costo de hoy no son los definitivos: el costo de 1717 subiría a 2056 con los 16 fraudes que faltan. Juzgar con datos incompletos podría llevar a una decisión distinta de la correcta, y aquí la cambia: con el costo incompleto, la semana no llega al umbral de retiro (1734).

```
            fraudes  recall  costo  madura  ajustar  retirar  decision
2026-11-02       73   0.767    827    True    False    False  mantener
2026-11-09       72   0.736    907    True    False    False  mantener
2026-11-16       76   0.276   2359    True     True    False   ajustar
2026-11-23       66   0.394   1717   False     True    False   esperar
```

`comprobar.py`: los 5 pasos `OK`.

**Respuesta 2:** ¿qué origen de tarjeta te salió para revisar? Ponlo en la unidad de quien paga: de cada 100 compras legítimas de ese grupo, ¿a cuántas el sistema las manda a revisión? ¿Y en el total?

Las **tarjetas extranjeras**: 244 pagos legítimos antes del 16 de noviembre, con una tasa de falsas alarmas de **0.098**, contra 0.035 del total.

En la unidad de quien paga: **de cada 100 compras legítimas con tarjeta extranjera, el sistema manda unas 10 a revisión**. En el total, unas 3 o 4 de cada 100 (con las nacionales, menos de 3). Un turista que paga su viaje tiene casi tres veces más probabilidad que el resto de que su pago quede retenido sin haber hecho nada. Las tarjetas extranjeras son el 9 % de los pagos, así que su tasa alta casi no mueve el total y nadie la ve si no la busca.

**Respuesta 3:** ese grupo aparece en las semanas en que el modelo funcionaba bien: el recall era 0.77 y 0.74. ¿Ajustar, retirar o seguir igual? ¿Quién tendría que decidirlo, y qué necesita saber?

**Ajustar, no retirar.** Retirar dejaría sin protección contra el fraude a todos, incluidos los extranjeros, por un problema que es de un grupo. Seguir igual acepta que los turistas carguen con tres veces más revisiones, y eso no es neutro: es un trato distinto por el origen de la tarjeta. Las opciones de ajuste:

- un **umbral propio** para tarjetas extranjeras;
- reentrenar con más pagos extranjeros legítimos;
- o hacer que la revisión de esos pagos sea más rápida, para que el costo para el cliente baje aunque la tasa no cambie.

**Quién decide:** no el equipo de datos solo. Lo tendría que decidir la gerencia del producto de pagos, con el área legal o de cumplimiento, porque es un trato distinto por un atributo del cliente que puede tener implicancias regulatorias y de reputación.

**Qué necesita saber:**
- **El costo para los clientes:** 10 de cada 100 extranjeros legítimos revisados, contra 3 del resto, y cuánto tarda una revisión.
- **El beneficio:** si las extranjeras tienen más fraude real (su recall antes del cambio era 0.73, contra 0.75 de las nacionales, así que el modelo no las detecta mejor), y cuánto fraude se escaparía con un umbral más alto para ese grupo.
- **Que el problema no viene del cambio del 16:** ya estaba en las semanas buenas, así que arreglar el recall no lo arregla.
- **Las opciones con sus números:** cuántas falsas alarmas menos y cuántos fraudes más con cada una.

**Si terminas antes:** cambia `HOY` a `"2026-12-21"` y corre de nuevo. ¿Qué cambia en la semana del 23, y por qué una semana de espera cambió la decisión?

```
            fraudes  recall  costo  madura  ajustar  retirar  decision
2026-11-16       76   0.276   2359    True     True    False   ajustar
2026-11-23       82   0.402   2056    True     True     True   retirar
```

La semana del 23 pasa de `esperar` a **`retirar`**. Al 21 de diciembre ya pasaron los 21 días, la semana es madura y tiene sus **82 fraudes**, no 66. Su recall casi no cambia (0.394 → 0.402), pero su costo sube de **1717 a 2056** dólares por los 16 fraudes confirmados tarde, la mayoría no detectados. Con 2056, la semana supera el umbral de daño (2 × 867 = 1734), y como la del 16 también lo superó (2359), son **dos semanas seguidas con daño**: se cumple la condición de retiro.

Con los datos del 14, la semana del 23 parecía menos grave (1717, bajo el umbral). Si el script la hubiera juzgado ese día, habría dicho `ajustar` y no `retirar`: una decisión más blanda, tomada con datos incompletos. Esperar a que la verdad esté completa evitó subestimar el daño. (Volví a dejar `HOY = "2026-12-14"`.)

## Ejercicio 3: el criterio de retirada de tu proyecto

Usa tu proyecto en [`psets/proyecto/`](../../psets/README.md). Esta vez no hay plantilla.

### Entregable: `docs/criterio_retirada.md`

- **Qué reemplaza al modelo** si se apaga: la línea base de tu PSet 3, una regla o el proceso de antes, y qué pierde quien usa las predicciones mientras tanto.
- **Las condiciones**, cada una con su respuesta (revisar, ajustar o retirar), una métrica que tu monitoreo ya registra (la de desempeño, la de deriva o una de sistema), el umbral, cuántos períodos seguidos tiene que cumplirse y por qué ese número.
- **Al menos una condición por grupo:** el grupo de tus datos donde un error del modelo cae sobre alguien distinto (una zona, un tipo de cliente, un producto), con su métrica desagregada y el mínimo de casos para juzgarlo. Si en tu proyecto ninguno aplica, explica por qué.
- **Qué riesgo justifica cada condición:** operativo (lo que cuesta un error) o ético (a quién perjudica y si puede reclamar).
- **Quién decide y quién se entera** en cada respuesta, y qué tiene que cumplir una versión nueva para volver a producción.
- **Lo que tu criterio no ve:** una situación en que el modelo empeora sin que ninguna condición se cumpla.

**¿Qué condición de tu criterio se hubiera cumplido ya, con los datos de tu monitoreo de las Semanas 13 y 14?**

Ninguna completa, y una a medias. Con `python -m monitoreo.criterio_retirada 2026-09-01` sobre las 4 semanas simuladas de la Semana 13 (versión 1 y después versión 2), todas dan `mantener`.

**La condición 4, retirar** (el modelo cuesta más de 1.1 veces la línea base dos semanas seguidas), se cumplió **una semana**: el 3 de agosto la versión 1 costó 13.30 contra 11.64 de la línea base, **1.14 veces**. La semana siguiente ya estaba la versión 2, que costó 11.75 contra 11.32 (1.04), y la cadena se cortó. Si la versión 1 hubiera seguido y esa semana se hubiera repetido, se habría retirado, con razón: en ese momento el modelo era más caro que planificar con lo de hoy.

Del año de prueba de la Semana 14 se habría cumplido **la condición 2, revisar por deriva**, una vez (18 de mayo de 2026, PSI 0.038 en `log_media_prev_28d`), y **la condición 3, ajustar** (costo sobre 15.30 dos semanas seguidas), una vez, la semana del 11 de mayo de 2026 (17.41 y 15.55). La Amazonía (condición 5) nunca pasó de 18.7 % de emergencias sin recurso previsto: no se habría cumplido. El criterio completo, con cada umbral y por qué, está en `docs/criterio_retirada.md`.

**¿En qué grupo de tus datos el error del modelo perjudica más, y por qué ese y no otro?**

En la **Amazonía**. En el año de prueba, el **14.3 %** de sus emergencias reales quedó por encima de lo planificado, el doble que en la Sierra (7.0 %) y la Costa (7.6 %). Y ahí un error pesa más: en un cantón amazónico, una emergencia sin unidad prevista puede significar horas hasta que llegue la más cercana, mientras que en Quito o Guayaquil la ciudad reasigna entre muchas unidades. Quien sufre el error no tiene a quién reclamarle por un turno que no se planificó.

**Por qué ese y no otro:**
- **No Quito y Guayaquil**, aunque concentren el 24 % del error absoluto: tienen más emergencias, pero también más recursos para absorber un error, y su error ya domina el costo nacional, así que cualquier condición general los ve.
- **No los cantones chicos en general:** tienen 31 % de emergencias sin recurso previsto, pero ese porcentaje infla errores de 1 o 2 emergencias, y "chico" no es un grupo con el que se pueda hablar ni al que se pueda asignar un responsable. La Amazonía sí: tiene una coordinación zonal.
- **No Galápagos (Insular):** también tiene 14.9 %, pero son 3 cantones y unos 21 cantón-días por semana, muy pocos para juzgar una semana. Se revisa por trimestre.

La condición 5 alerta si la Amazonía pasa de 20 % dos semanas seguidas, con un mínimo de 2000 emergencias reales en la semana (tiene entre 3430 y 4196). En prueba nunca pasó de 18.7 %. Si cambia cómo se registran las emergencias solo en la Amazonía, la condición se cumple en el 98 % de las semanas, mientras la condición nacional la ve en el 6 %.

## Antes de la próxima sesión

**Sin lectura nueva.** La próxima sesión es el Laboratorio Integrador II: el recorrido de las Semanas 8 a 15 (warehouse en DuckDB, entrenamiento, registro, predicción por lotes, monitoreo y criterio de retirada) en un solo proyecto, sobre reservas de hotel. Llega con MLflow respondiendo en tu Codespace (`bash .devcontainer/mlflow-server.sh` desde la raíz si no responde). El PSet 4 vence ese día.
