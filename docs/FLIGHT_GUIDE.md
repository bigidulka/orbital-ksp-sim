# Orbital · управление и проверка

Запускай из корня проекта в Linux с OpenGL. Для свободной игры выполни `./target/release/sim_app`. Для показа с отключённой вертикальной синхронизацией используй `./target/release/sim_app --demo --no-vsync`.

## Первые минуты

1. В ангаре начни с Orbital Starter Mk-I. Выбирай детали в десяти разделах. Фильтры диаметра, бокового крепления и совместимости можно комбинировать. Наведи указатель на модель для вращения.
2. Place размещает деталь, Move сдвигает её по осям, Rotate поворачивает по кольцам, Root меняет корень. Шаг поворота — 5°, 15° или свободный. Зеркальные копии можно изменять отдельно. Проверь Δv, тяговооружённость и ступени.
3. Нажми Launch. На площадке G запускает помощника выхода на орбиту. Пробел активирует следующую ступень. Системы, дополнительные модели физики, перекачка и десять групп действий доступны через Systems.
4. F5 и F9 сохраняют и возвращают мир. Переход в VAB сохраняет полёт в памяти, повторный запуск добавляет аппарат. Revert to Launchpad возвращает к старту. Revert to VAB отменяет запуск с возвратом прежней стоимости. Recover завершает полёт исправного аппарата на родной планете.
5. В окне флота доступны выбор аппарата, цель, стыковка и выход. Для возврата к кораблю используй Board в пределах 12 м при относительной скорости до 2 м/с. На твёрдой поверхности собери образец через Sample и выполни Analyze после посадки в кабину.

## Показ

F6 или Demo запускают девять эпизодов за 90 секунд. Esc возвращает исходную сессию. Enter передаёт управление текущей сценой в тренировочном режиме. После перехвата F6 восстанавливает сессию. В тренировке запись мира отключена. Эпизоды используют подготовленные состояния. Показ не доказывает прохождение экспедиции.

## Данные

Слот быстрого сохранения — `data/saves/quicksave.toml`, предыдущая исправная запись — `quicksave.bak`. При замене V1 сохраняется копия `quicksave.v1.bak`. В старом формате отсутствовавшие фоновые суда не восстанавливаются. Существующий профиль `career.toml` служит источником миграции. Новые профили хранятся в `campaign.toml` и `sandbox.toml`. Черновик ангара — `workshop-draft.toml`. Сохраняй весь каталог `data/saves` при переносе установки.

## Повторяемый прогон

Для проверки используй отдельный рабочий каталог. Тест полётов создаёт изолированную копию данных и удаляет её при завершении. Для GUI нужен пустой каталог, графическая сессия и ImageMagick. Скрипт бенчмарка запишет JSON и PNG в текущем рабочем каталоге.

```bash
root="$PWD"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
nice -n 10 ionice -c 3 cargo build --workspace --release --locked --offline
nice -n 10 ionice -c 3 cargo test --workspace --release --locked --offline
nice -n 10 ionice -c 3 target/release/sim_app --smoke-test
parent="$HOME/Projects/_tmp/orbital-verification"
mkdir -p "$parent"
nice -n 10 ionice -c 3 python3 scripts/verify_flight.py "$parent" --stress
cd "$(mktemp -d "$parent/tour-XXXXXX")"
nice -n 10 ionice -c 3 python3 "$root/scripts/benchmark_tour.py"
cd "$(mktemp -d "$parent/steady-XXXXXX")"
nice -n 10 ionice -c 3 python3 "$root/scripts/benchmark_tour.py" --steady
```

Команды передаются как отдельные аргументы `sim_app headless` или через локальный `sim_app ctl --sock <путь>`. Для записи PNG и реального времени кадра требуется графическое окно с `--ctl-sock <путь>`.

| Задача | Команды |
|---|---|
| Показ и графика | `demo start`, `demo seek 48`, `demo take`, `demo stop`, `quality auto`, `quality native`, `quality balanced`, `quality fast`, `quality 85` |
| Измерения | `benchmark start`, `benchmark report`, `benchmark stop`, `screenshot frame.png` |
| Флот | `fleet`, `target 2`, `switch_vessel 2`, `dock`, `undock`, `transfer_crew out`, `transfer_crew in` |
| Экспедиция | `eva`, `sample`, `eva_flag Base`, `board`, `analyze_samples`, `recover` |
| Миссия | `save_slot mission`, `load_slot mission`, `revert pad`, `revert vab` |
| Системы | `queue_burn 240 25 0 0` задаёт задержку в секундах и три компонента Δv. `next_burn` переключает узел. `transfer 3 6 lox 0.1` задаёт UID баков, ресурс и объём |
