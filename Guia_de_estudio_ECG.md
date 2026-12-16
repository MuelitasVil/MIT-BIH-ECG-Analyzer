# Guía de estudio del proyecto MIT-BIH ECG Analyzer

## 1. Temas que aborda el proyecto

| Tema | Qué debes poder explicar |
|---|---|
| ECG y muestreo | El ECG registra diferencias de potencial eléctrico. El complejo QRS se asocia con la despolarización ventricular. A 360 Hz, cada segundo contiene 360 muestras por canal. |
| Formato WFDB | El archivo .hea describe los canales y la frecuencia de muestreo. El .dat contiene la señal y el .atr incluye, entre otros eventos, las posiciones y etiquetas de los latidos de referencia. |
| Espectro y filtros | La densidad espectral de potencia, estimada con Welch, indica cómo se reparte la potencia por frecuencia. El pasa altas de 0,5 Hz atenúa variaciones lentas de la línea base. El notch atenúa una banda estrecha centrada en 60 Hz o 30 Hz, según la opción elegida. |
| Detección de QRS | Se buscan cambios rápidos asociados a los QRS. La evaluación cuenta aciertos, falsos positivos y latidos omitidos con un emparejamiento uno a uno y tolerancia de ±150 ms. |
| Frecuencia cardíaca | El método R–R mide el tiempo entre detecciones consecutivas. La autocorrelación desplaza la señal respecto de sí misma y busca un retraso donde se parezca nuevamente. Si el período estimado es T segundos, la frecuencia es 60/T latidos por minuto. |
| Clasificación supervisada | Una red neuronal toma una ventana centrada en un latido y estima su grupo a partir de la forma de onda. |
| Sonificación | La aplicación convierte la señal eléctrica en un WAV. Cambiar la velocidad modifica el tono y la duración de la reproducción. |

**Ejemplo para recordar.** Si dos latidos sucesivos están separados por 288 muestras a 360 Hz, el intervalo es 288/360 = 0,8 s. Un período de 0,8 s equivale a 75 latidos por minuto.

## 2. Cómo funciona el programa

1. **Lee el registro.** WFDB interpreta el encabezado y las muestras. En la app eliges un canal y un intervalo de tiempo. El .atr agrega la referencia si está disponible.
2. **Compara tres condiciones.** Analiza el mismo segmento original, con pasa altas y con notch. Los filtros se aplican en ambas direcciones para evitar un desfase neto en el análisis fuera de línea.
3. **Detecta latidos.** Calcula diferencias entre muestras consecutivas, las eleva al cuadrado y las promedia localmente. La energía resultante destaca los cambios pronunciados. El detector busca máximos separados y ajusta su posición en la señal.
4. **Estima y evalúa.** Calcula la frecuencia por R–R y por autocorrelación. Con referencia, calcula sensibilidad = TP/(TP+FN), precisión = TP/(TP+FP) y F1 como media armónica de ambas. El lote exporta estas comparaciones al CSV.
5. **Clasifica si se activa la opción.** Con MLII seleccionada, toma la señal original alrededor de los QRS detectados en la condición seleccionada. Si se activa el modo con .atr, usa las posiciones anotadas y permite comparar las clases. La app presenta las etiquetas sobre la gráfica y puede reproducir el segmento como audio.

El detector responde **«¿dónde ocurrió el latido?»**. El clasificador responde **«¿qué grupo estima para esa ventana?»**. Por ejemplo, si el detector omite un QRS, el clasificador no recibe una ventana para ese latido en el modo de detección automática.

## 3. Cómo funciona el modelo y cómo fue entrenado

### Cómo predice

La app integra el **CNN+MLP** de Rinil Parmar. Recorta una ventana de 256 muestras de ECG alrededor de cada posición, equivalente a unos 0,71 segundos a 360 Hz. Estandariza cada ventana restando su media y dividiendo por su desviación estándar, con un término pequeño para estabilizar el cálculo. La red recibe las amplitudes ordenadas en el tiempo.

- **CNN 1D.** Aplica filtros aprendidos sobre fragmentos de la onda para reconocer patrones locales. Los bloques usan convolución, normalización, ReLU y reducción temporal. ReLU conserva valores positivos y lleva a cero los negativos.
- **MLP.** Combina las características resumidas por la CNN y produce cinco puntuaciones brutas, llamadas logits.
- **Softmax.** Convierte los logits en puntuaciones entre 0 y 1 que suman 1. La aplicación muestra el grupo con mayor puntuación. Ese valor expresa la preferencia del modelo y requiere calibración independiente para interpretarse como probabilidad fiable de acierto.

| Grupo | Etiqueta que muestra la aplicación |
|---|---|
| N | Normal o no ectópico según la agrupación del autor |
| S | Ectópico supraventricular |
| V | Ectópico ventricular |
| F | Latido de fusión |
| Q | No clasificable o estimulado |

En particular, el código del autor agrupa las anotaciones L y R dentro de N. Por eso un resultado N describe una categoría del entrenamiento y no declara que el ECG completo sea normal.

### Cómo aprendió

1. **Datos y etiquetas.** El autor extrajo ventanas de MIT-BIH alrededor de las posiciones del .atr, agrupó sus etiquetas en cinco clases y normalizó cada ventana. Su código de preparación toma el primer canal de cada registro, que suele ser MLII. La app habilita el modelo únicamente cuando la derivación seleccionada se llama MLII.
2. **Partición.** El código distribuye las ventanas de latidos en 70 % para entrenamiento, 15 % para validación y 15 % para prueba. La estratificación conserva proporciones de clases similares. Como la división se realiza por ventanas, latidos del mismo paciente pueden aparecer en varios conjuntos.
3. **Ajuste de pesos.** La red predijo etiquetas para lotes de ventanas. La entropía cruzada ponderada penalizó los errores con pesos por clase para dar más importancia a las menos frecuentes. Mediante retropropagación y el optimizador Adam se ajustaron los pesos. La ficha indica un máximo de 50 épocas y parada temprana con paciencia de 10.
4. **Evaluación e integración.** El autor reporta 98 % de exactitud y 90,19 % de F1 macro para el CNN+MLP en su conjunto de prueba. F1 macro promedia el F1 de las cinco clases por igual. Nuestro programa carga los pesos publicados y los usa para inferencia. La evaluación del autor y la prueba con el registro 100 describen su desempeño en ese contexto. Generalizar a pacientes nuevos exige evaluación con pacientes separados.

### Preguntas para practicar

- **¿Por qué el modelo recibe las muestras y no el CSV de resultados?** Porque aprendió patrones en la forma de onda de cada latido. Las métricas y la frecuencia cardíaca son resúmenes que el modelo no usa como entrada.
- **¿Por qué la aplicación clasifica la señal original aunque se elija un filtro?** Porque el filtro seleccionado puede cambiar los centros propuestos por el detector y la red se entrenó con ventanas de señal original normalizadas. Así se mantiene el tipo de entrada con el que se entrenó.
- **¿Qué pasa si un filtro atenúa la banda de 60 Hz pero no cambia el F1?** Hubo un cambio espectral y el detector mantuvo su desempeño bajo esa condición. Son resultados compatibles.
- **¿Qué cambia al centrar las ventanas con el .atr?** Se reduce la influencia de errores de localización del detector y se puede comparar el grupo estimado con la etiqueta de referencia. La salida sigue siendo una clasificación experimental por latido.

## Fuentes

- [Ficha del CNN+MLP en Hugging Face](https://huggingface.co/Rinil-Parmar/ecg-arrhythmia-kan-comparison)
- [Código del autor para preparar los latidos](https://github.com/Rinil-Parmar/ecg-arrhythmia-kan-comparison/blob/3b53833acb1ee1395c158a5796e6540356242ed7/src/data/preprocess.py)
- [Código del autor para dividir las ventanas](https://github.com/Rinil-Parmar/ecg-arrhythmia-kan-comparison/blob/3b53833acb1ee1395c158a5796e6540356242ed7/src/data/loader.py)
- [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/)
