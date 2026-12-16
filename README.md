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

Condiciones comparadas sobre el mismo segmento: original, Butterworth pasa altas de orden 2 con corte de 0,5 Hz, y notch de segundo orden con Q de 30. Ambos filtros se aplican hacia adelante y hacia atrás. El notch predeterminado es de 60 Hz como condición experimental. Revisa los espectros antes de atribuir un pico a interferencia. Para evaluar 30 Hz, ejecuta de nuevo con `--notch-hz 30 --out resultados_30hz`. El detector exploratorio usa la energía de la pendiente. Los latidos se emparejan cronológicamente uno a uno con tolerancia de ±150 ms. Para la prueba de distorsión, elige un segmento sin un pico marcado en la frecuencia de rechazo y compara la forma de los QRS cerca de las anotaciones. La presencia de dos valores de frecuencia distintos puede revelar ambigüedad en la autocorrelación o fallos de detección.

## Aplicación local

```powershell
python -m streamlit run app.py
```

Sube los archivos de un mismo registro MIT-BIH (`.hea` y `.dat`, más `.atr` opcional). Elige el canal, el segmento y la frecuencia del notch. La app muestra la señal con detecciones, el espectro y las métricas. También permite escuchar y descargar un WAV generado a partir de la señal eléctrica. Aumentar la velocidad desplaza el contenido hacia frecuencias más audibles y acorta el tiempo de reproducción. La amplitud del WAV se normaliza por segmento, así que el audio no sirve para comparar amplitudes entre filtros.

El software es un prototipo académico. Las anotaciones de MIT-BIH sirven para evaluar detección y estimación de frecuencia. Un diagnóstico clínico requeriría una tarea diagnóstica definida, datos adecuados y validación independiente.

El ejemplo de descarga original se incluye en `hello_ecg.py`. El lote y la app usan datos locales y no necesitan descargar el registro durante el análisis.

## Clasificación experimental de latidos

En la app, selecciona la derivación MLII y activa **Clasificar los latidos del segmento**. El clasificador CNN+MLP extrae 256 muestras de la señal original alrededor de cada posición y normaliza la ventana con z-score. El filtro seleccionado modifica las posiciones propuestas por el detector, mientras que el clasificador recibe la señal original. Los latidos cercanos a los bordes, las ventanas planas y las ventanas con valores no finitos quedan fuera.

La app muestra conteos por grupo, puntuación de salida (softmax) y marcas sobre el ECG. Si subes el .atr, la opción **Centrar en los latidos anotados (.atr)** compara las etiquetas con la agrupación usada por el autor. La concordancia es descriptiva: los registros MIT-BIH pueden haber sido usados en el entrenamiento. La etiqueta N agrupa varios tipos de latido y carece de valor como dictamen sobre el registro completo.

Los pesos se incluyen para ejecutar el modelo en CPU sin enviar señales a un servicio externo. El archivo model/cnn_mlp_weights.pth contiene únicamente los pesos extraídos del checkpoint de [Hugging Face](https://huggingface.co/Rinil-Parmar/ecg-arrhythmia-kan-comparison/tree/b1c8477c395df183ec2327c4b0dbab63d912c833). La arquitectura proviene del [repositorio del autor](https://github.com/Rinil-Parmar/ecg-arrhythmia-kan-comparison/tree/3b53833acb1ee1395c158a5796e6540356242ed7) y conserva su licencia MIT en model/LICENSE.
