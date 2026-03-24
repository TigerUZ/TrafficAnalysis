# NetworkAnalysis

## Быстрый запуск

1. Создайте и активируйте виртуальное окружение (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Установите зависимости:

```powershell
pip install -r requirements.txt
```

3. Запустите обработку CSV (пример):

```powershell
python run.py path/to/hh.csv
```

4. Выходные файлы (`x_data.npy`, `y_data.npy`) будут сохранены в:

```
src/network_analysis/output/<имя_csv_без_расширения>/
```

Примечания:
- `run.py` использует пакет `src/network_analysis` (пакет с парсерами и трансформациями).

## Запуск регрессии (HW5)

1. Обучение модели:

> **Важно:** Если вы запускаете команду из корня проекта, добавьте src в PYTHONPATH, чтобы Python нашёл пакет network_analysis. В PowerShell используйте:

```powershell
$env:PYTHONPATH="src"
python -m network_analysis.regression.train src/network_analysis/output/hh/x_data.npy src/network_analysis/output/hh/y_data.npy
```

Или перейдите в папку src и запустите:

```powershell
cd src
python -m network_analysis.regression.train ../network_analysis/output/hh/x_data.npy ../network_analysis/output/hh/y_data.npy
cd ..
```

2. Предсказания и метрики:

```powershell
python -m network_analysis.regression.predict src/network_analysis/output/hh/x_data.npy --y-true-path src/network_analysis/output/hh/y_data.npy
```

3. Все выходные файлы (модель, предсказания) сохраняются в:

```
src/network_analysis/output/regression/
```

Параметры путей можно менять через аргументы командной строки.
