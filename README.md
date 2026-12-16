# MIT-BIH ECG Analyzer

Proyecto académico para comparar la detección de complejos QRS y las estimaciones de frecuencia cardíaca antes y después de aplicar filtros digitales. Usa registros locales de la [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/).

## Instalación en PowerShell

Abre PowerShell en la carpeta donde están los scripts. La primera vez, crea y activa el entorno virtual e instala las dependencias:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Cuando abras una terminal nueva, vuelve a la carpeta del proyecto y ejecuta únicamente `.\.venv\Scripts\Activate.ps1` para activar el entorno existente. Cuando aparezca `(.venv)`, puedes ejecutar la aplicación o el análisis por lotes desde esa misma terminal.

## Análisis por lotes

Cada registro corresponde a un encabezado `.hea`, un archivo de señal `.dat` y unas anotaciones de referencia `.atr`. Ponlos en `files/` o indica la ruta de la carpeta que ya tienes. El script descubre los encabezados del primer nivel. Por defecto procesa el primer canal de cada registro y documenta la derivación usada en el CSV. Para comparar una sola derivación, añade `--channel MLII`. Los registros sin esa derivación se listan en las incidencias.

```powershell
python batch_ecg.py --files .\files --out .\resultados
```

Para un piloto rápido añade `--seconds 30`. De forma predeterminada se procesa el registro completo. La salida `comparacion.csv` contiene una fila por registro y condición. Incluye detecciones, TP, FP, FN, sensibilidad, precisión, F1, frecuencia por R–R y autocorrelación, errores respecto a la frecuencia calculada de las anotaciones, potencia en la banda del notch (±1 Hz) y RMSE frente a la señal original en ventanas de ±120 ms alrededor de los latidos anotados. El RMSE mide cambio de forma, sin identificar por sí solo su causa. `incidencias.csv` se genera si existen registros que no pudieron procesarse.

Condiciones comparadas sobre el mismo segmento: original, Butterworth pasa altas de orden 2 con corte predeterminado de 0,5 Hz (ajustable con `--highpass-hz`), y notch de segundo orden con Q de 30. Ambos filtros se aplican hacia adelante y hacia atrás. El notch predeterminado es de 60 Hz como condición experimental. Revisa los espectros antes de atribuir un pico a interferencia. Para evaluar 30 Hz, ejecuta de nuevo con `--notch-hz 30 --out resultados_30hz`. El detector exploratorio usa la energía de la pendiente. Los latidos se emparejan cronológicamente uno a uno con tolerancia de ±150 ms. Para la prueba de distorsión, elige un segmento sin un pico marcado en la frecuencia de rechazo y compara la forma de los QRS cerca de las anotaciones. La presencia de dos valores de frecuencia distintos puede revelar ambigüedad en la autocorrelación o fallos de detección.

## Laboratorio de señales para la exposición

Arranca con el mismo comando de la aplicación. La primera página genera una mezcla de 0,2 Hz, 5 Hz y 60 Hz con la configuración predeterminada. Puedes editar sus componentes o cargar un CSV de una columna sin encabezado e indicar su frecuencia de muestreo. Selecciona Sin filtro, Pasa altas, Notch o Pasa altas + notch y ajusta el corte o la frecuencia de rechazo. Las gráficas muestran la entrada y la salida en tiempo y en frecuencia (amplitud FFT unilateral), con escalas comunes para la comparación. Puedes acercar la vista o ver la diferencia entre entrada y salida.

Para la exposición, muestra primero los tres picos, aplica notch a 60 Hz y luego pasa altas a 0,5 Hz. El guion aparece al pie del laboratorio. Cambia a **Analizador de ECG** en la barra lateral para aplicar los mismos conceptos a los archivos MIT-BIH.

## Aplicación local

```powershell
python -m streamlit run app.py
```

Sube los archivos de un mismo registro MIT-BIH (.hea y .dat, más .atr opcional). Elige el canal y el segmento. En la barra lateral puedes ajustar el corte del pasa altas (0,5 Hz por defecto) y la frecuencia del notch (30 o 60 Hz). Los cuatro espectros se muestran por separado y comparten la escala. En el selector de señal, **Pasa altas + notch** aplica primero el pasa altas y luego el notch sobre su salida, con los valores de la barra lateral. La condición combinada también aparece en la tabla de métricas de la app. Selecciona **Ampliar frecuencias bajas** para ver mejor el entorno del corte.

En **Modo de audio**, elige **Forma de onda ECG** para sonificar las muestras de la señal seleccionada. Elige **Pulsos QRS audibles** y velocidad **1×** para escuchar un tono de 180 Hz por cada QRS detectado, conservando la separación temporal entre latidos. En ambos modos puedes aplicar una **Ganancia del audio** de hasta +24 dB. Con ganancia positiva se comprimen los picos para evitar saturación. El WAV se normaliza por segmento y los pulsos son tonos sintéticos que representan el ritmo de las detecciones.

El software es un prototipo académico. Las anotaciones de MIT-BIH sirven para evaluar detección y estimación de frecuencia. Un diagnóstico clínico requeriría una tarea diagnóstica definida, datos adecuados y validación independiente.

El ejemplo de descarga original se incluye en `hello_ecg.py`. El lote y la app usan datos locales y no necesitan descargar el registro durante el análisis.

### Acercamiento de la gráfica temporal

En **ECG en el tiempo**, puedes ver el segmento completo, seleccionar un rango en segundos o escoger un intervalo R–R entre dos detecciones consecutivas. La opción **Mostrar diferencia: original − filtrada** añade un panel con la diferencia en mV cuando se selecciona un filtro. Este acercamiento solo afecta la gráfica temporal. El análisis y el WAV utilizan el segmento cargado.

## Clasificación experimental de latidos

En la app, selecciona la derivación MLII y activa **Clasificar los latidos del segmento**. El clasificador CNN+MLP extrae 256 muestras de la señal original alrededor de cada posición y normaliza la ventana con z-score. El filtro seleccionado modifica las posiciones propuestas por el detector, mientras que el clasificador recibe la señal original. Los latidos cercanos a los bordes, las ventanas planas y las ventanas con valores no finitos quedan fuera.

La app muestra conteos por grupo, puntuación de salida (softmax) y marcas sobre el ECG. Si subes el .atr, la opción **Centrar en los latidos anotados (.atr)** compara las etiquetas con la agrupación usada por el autor. La concordancia es descriptiva: los registros MIT-BIH pueden haber sido usados en el entrenamiento. La etiqueta N agrupa varios tipos de latido y carece de valor como dictamen sobre el registro completo.

Los pesos se incluyen para ejecutar el modelo en CPU sin enviar señales a un servicio externo. El archivo model/cnn_mlp_weights.pth contiene únicamente los pesos extraídos del checkpoint de [Hugging Face](https://huggingface.co/Rinil-Parmar/ecg-arrhythmia-kan-comparison/tree/b1c8477c395df183ec2327c4b0dbab63d912c833). La arquitectura proviene del [repositorio del autor](https://github.com/Rinil-Parmar/ecg-arrhythmia-kan-comparison/tree/3b53833acb1ee1395c158a5796e6540356242ed7) y conserva su licencia MIT en model/LICENSE.
