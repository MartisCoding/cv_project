# CV Project Template

Учебный проект по компьютерному зрению, оформленный по требованиям из задания: полный ML pipeline, модульная структура, минимум 5 современных моделей, воспроизводимые эксперименты и сравнение результатов.

## Что реализовано

- Пайплайн для задачи детекции объектов на изображениях.
- Поддержка пяти моделей: YOLO, Faster R-CNN, SSD, EfficientDet и DETR.
- Загрузка датасета в формате COCO.
- Предобработка, аугментации, обучение, оценка и сбор метрик.
- Конфигурация экспериментов через YAML.
- Шаблон отчёта с разделами, соответствующими заданию.

## Рекомендуемый датасет

По умолчанию проект ориентирован на KITTI для транспортной предметной области. Для локального запуска поместите распакованный KITTI Object Detection в структуру:

- изображения в `data/raw/kitti/training/image_2/`
- разметку в `data/raw/kitti/training/label_2/`

Для YOLO-ветки дополнительно нужно подготовить YOLO-разметку через конвертер проекта:

```bash
python -m src.dataset.convert_kitti --images-dir data/raw/kitti/training/image_2 --labels-dir data/raw/kitti/training/label_2 --output-dir data/processed/kitti_yolo
```

После этого в `data/processed/kitti_yolo/kitti.yaml` появится конфигурация для Ultralytics YOLO.

При необходимости пути можно изменить в `configs/default.yaml`.

## Запуск

Установка зависимостей:

```bash
pip install -r requirements.txt
```

Запуск сравнения всех моделей:

```bash
python main.py --config configs/default.yaml --compare
```

Запуск одной модели:

```bash
python main.py --config configs/default.yaml --model faster_rcnn
```

Подготовка KITTI под YOLO:

```bash
python -m src.dataset.convert_kitti
```

## Структура

- `data/` — исходные и обработанные данные.
- `src/dataset/` — загрузка и предобработка данных.
- `src/models/` — обёртки моделей.
- `src/training/` — логика обучения.
- `src/evaluation/` — метрики и оценка.
- `src/utils/` — общие функции.
- `configs/` — конфигурации экспериментов.
- `results/` — графики, логи и предсказания.
- `notebooks/` — исследовательский анализ.
- `report.md` — шаблон научного отчёта.

## Важно

Код оформлен как рабочий шаблон под полный цикл проекта. Для фактического обучения нужно подключить датасет, проверить доступность GPU и при необходимости настроить конкретные гиперпараметры под выбранный набор данных.