# Orbital · V15.1 и V15.2

Состояние работ по плану 18db6b6. Артефакты хранятся отдельно от проекта. Все проверки используют копии данных. Команды для повторения приведены ниже.

| ID | Проверка и доказательство | Состояние |
|---|---|---|
| A01 | isolated, profiles · Q1 до и после F9, два полных профиля, оплаченная награда в receipts | Дополнительная проверка восстановления после ревью |
| A02 | receipts · Q2 в обе стороны, флот до старта, цена и защита от второй отмены | Дополнительная проверка восстановления после ревью |
| A03 | blueprints/catalog.json · дубли и Unicode. blueprint_interrupted_replace_and_collision_leave_last_copy_intact в журнале тестов | Проверено |
| A04 | bad_slots/faults.json · 18 отказов Q3 и Q12, сверка мира и резерва. Проверка мода в migrations | Дополнительная проверка восстановления после ревью |
| A05 | migrations/migrations.json · архив ecf200d, прежний флот, два узла, отчёт о потерях и недостающем моде | Дополнительная проверка восстановления после ревью |
| A06 | private_keyboard · F5, перезапуск, кнопка «Продолжить», резерв, несовместимая версия, «Сохранить и выйти» | Дополнительная проверка восстановления после ревью |
| A07 | private_keyboard/target.png · F9 и 300 км. quickload_fifty_ms_before_breakup_matches_uninterrupted_flight в журнале тестов | Проверено |
| A08 | flags · Q4, суша, вода, кабина и зонд, оплата флага при EVA в отдельном тестовом контракте | Проверено |
| B01 | scene.json в двух окнах, хеши мира и схемы, свет и события, исключение учебного полёта в isolated | Проверено |
| B02 | Q5, verify_v15.py parity, 555 отдельных шагов, одна команда, два окна, пролёт через условия контракта | Проверено |
| B03 | Q6, 4096 и 8192 с, облака и волны. См. *-clock.json, *-cloud.png | Проверено |
| B04 | Статистика отдельных проходов в двух порядках, passes.json | Проверено |
| B05 | pacing.json · 60, 120 и без ограничения, перегрузка 2720×1680 и постепенное восстановление | Проверено |
| B06 | restart.json, native.png и scaled.png · разрешение сцены и HUD, настройки после перезапуска | Проверено |
| B07 | layers.json и index.html · маски, гистограммы и два отрицательных контроля | Проверено |

## Повторение

Запускать из корня проекта после сборки release. Значение S указывает на новую папку испытаний под ~/Projects/_tmp. Для каждого прогона нужен новый подкаталог. Для графических опытов требуется сеанс X11 с OpenGL. Зависимости скрипта включают Python 3.11+, NumPy и Pillow.

```bash
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
nice -n 10 ionice -c 3 python3 scripts/verify_quality.py "$S/quality"
nice -n 10 ionice -c 3 python3 scripts/verify_layers.py "$S/layers"
nice -n 10 ionice -c 3 python3 scripts/verify_frame_clock.py "$S/frames"
nice -n 10 ionice -c 3 python3 scripts/verify_saves.py "$S/saves" --old-fleet "$S/before/old-burn/data/saves/flight_end.toml"
nice -n 10 ionice -c 3 python3 scripts/verify_v15.py "$S/current" parity
nice -n 10 ionice -c 3 python3 scripts/verify_v15.py "$S/current" rockets --before "$S/before/rockets/telemetry.json"
```

Контрольный набор before получен командой `baseline --binary <исходная сборка>` на 18db6b6. Запускать только с прежним исполняемым файлом, так как эта команда воспроизводит исходные ошибки. Проверка rockets сравнивает каждое поле телеметрии полёта на четвёртой секунде. В parity мир до и после съёмки на паузе сверяется целиком, снимки двух окон сравниваются по средней абсолютной ошибке каналов.

Проверка клавиш и кнопок использует Xwayland в отдельном окне, xdotool и python-xlib. Обновление деталей поддерживает явные пары старого и нового ID в data/part_renames.toml. Исходный слот остаётся на диске. В V1 не было профиля и полной очереди. Такой мир открывается в тренировке песочницы.
