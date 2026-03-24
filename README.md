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
