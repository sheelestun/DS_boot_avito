# Avito DS Bootcamp · ранжирование объявлений

Решение обучает три модели CatBoostClassifier на днях 0–3. Каждая модель получает свою подвыборку из 80% целых выдач. Используются исходные признаки, относительные показатели внутри выдачи, история просмотров и совпадение запроса с заголовком, включая символьный TF‑IDF. IDF обучается на заголовках выбранных обучающих дней.

Скор равен сумме средней вероятности открытия без контакта и тройной средней вероятности контакта. На контрольном дне 4 решение показало **0,297249 NDCG@10** при **0,263564** у pCTR.

## Как воспроизвести результат

Используйте Python 3.13. Положите `train.csv.gz`, `test.csv.gz` и `pack_submission.py` из архива задания в каталог `data/`. Запускайте команды из корня репозитория в активном виртуальном окружении.

```bash
python -m pip install -r requirements.txt
python train.py --train data/train.csv.gz --model-dir artifacts/train_0-3
python predict.py --input data/test.csv.gz --model-dir artifacts/train_0-3 --output submission.csv
python data/pack_submission.py submission.csv --candidates data/test.csv.gz --output submission-top10.txt
```

`train.py` сохраняет три модели, обученный TF‑IDF и параметры в `artifacts/train_0-3`. `predict.py` формирует CSV со столбцами `search_id,item_id,score`. Для проверки на Stepik используется содержимое `submission-top10.txt`.
