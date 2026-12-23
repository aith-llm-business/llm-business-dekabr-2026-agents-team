# Результаты замера сборки контекста

- Харнесс: `agents/baseline_memory_business_rules`
- Эмбеддер: HashingEmbedder (локальный мок)
- K для поиска таблиц: 5, вес векторной части: 0.7

## search_tables

| ID | Категория | Вопрос | Эталон | Первые 5 результатов | Recall@5 | Пройден |
| --- | --- | --- | --- | --- | --- | --- |
| S01 | типичные | Сколько сотрудников сейчас работает в компании? | HumanResources_Employee | HumanResources_Employee (0.57), Person_Person (0.50), HumanResources_EmployeeDepartmentHistory (0.43), Sales_Customer (0.39), HumanResources_JobCandidate (0.38) | 1.00 | да |
| S02 | типичные | Какая выручка от продаж была в 2024 году? | Sales_SalesOrderHeader | Sales_SalesPerson (0.52), Sales_SalesTerritory (0.50), Sales_SalesOrderHeader (0.42), Production_TransactionHistory (0.42), Production_TransactionHistoryArchive (0.34) | 1.00 | да |
| S03 | типичные | Какие поставщики считаются предпочтительными? | Purchasing_Vendor | Purchasing_Vendor (0.64), Purchasing_ProductVendor (0.38), Purchasing_PurchaseOrderHeader (0.37), Person_BusinessEntity (0.36), Purchasing_PurchaseOrderDetail (0.30) | 1.00 | да |
| S04 | типичные | Сколько товара сейчас лежит на складах? | Production_ProductInventory | Production_Location (0.48), Production_WorkOrder (0.43), Production_ProductCostHistory (0.34), Production_ProductInventory (0.33), Production_ProductListPriceHistory (0.33) | 1.00 | да |
| S05 | типичные | Какие скидки и акции действовали в 2024 году? | Sales_SpecialOffer | Sales_SpecialOffer (0.60), Sales_SalesReason (0.37), Sales_SalesTerritory (0.36), Sales_SalesPerson (0.35), Purchasing_ShipMethod (0.24) | 1.00 | да |
| S06 | сложные | Кто из менеджеров по продажам выполнил квоту за 2024 год? | Sales_SalesPersonQuotaHistory, Sales_SalesOrderHeader | Sales_SalesPerson (0.59), Sales_SalesPersonQuotaHistory (0.55), Person_ContactType (0.42), Sales_SalesTerritory (0.37), Production_TransactionHistory (0.36) | 0.50 | НЕТ |
| S07 | сложные | Сколько сотрудников в каждом подразделении? | HumanResources_EmployeeDepartmentHistory, HumanResources_Department | HumanResources_EmployeeDepartmentHistory (0.61), HumanResources_Department (0.52), HumanResources_Employee (0.37), Purchasing_ProductVendor (0.35), Person_BusinessEntity (0.33) | 1.00 | да |
| S08 | сложные | Какие категории товаров принесли больше всего выручки? | Sales_SalesOrderDetail, Production_Product, Production_ProductSubcategory, Production_ProductCategory | Production_ProductCategory (0.62), Production_ProductSubcategory (0.58), Production_Product (0.33), Production_ProductCostHistory (0.33), Production_ProductInventory (0.32) | 0.75 | НЕТ |
| S09 | сложные | У каких поставщиков больше всего товара отклонено при приёмке? | Purchasing_PurchaseOrderDetail, Purchasing_PurchaseOrderHeader, Purchasing_Vendor | Purchasing_Vendor (0.56), Purchasing_ProductVendor (0.55), Purchasing_PurchaseOrderDetail (0.54), Purchasing_PurchaseOrderHeader (0.49), Person_BusinessEntity (0.44) | 1.00 | да |
| S10 | пограничные (synonym) | Сколько у нас людей в штате? | HumanResources_Employee | Person_StateProvince (0.44), Sales_SalesTaxRate (0.30), Sales_SalesOrderHeader (0.23), Purchasing_PurchaseOrderHeader (0.18), HumanResources_Employee (0.18) | 1.00 | да |
| S11 | пограничные (mixed_language) | Топ sales reps по revenue за прошлый год | Sales_SalesOrderHeader либо Sales_SalesPerson | Sales_SalesPerson (0.66), Sales_SalesTerritory (0.59), Production_TransactionHistoryArchive (0.43), Production_TransactionHistory (0.31), Sales_SalesTerritoryHistory (0.31) | 1.00 | да |
| S12 | пограничные (typo) | Сколько закзов поставщекам оформили в 2024 году? | Purchasing_PurchaseOrderHeader | Purchasing_PurchaseOrderHeader (0.55), Sales_SalesTerritory (0.53), Sales_SalesPerson (0.50), Production_TransactionHistoryArchive (0.44), Production_TransactionHistory (0.43) | 1.00 | да |
| S13 | пограничные (ambiguous) | Покажи заказы за июнь 2025 года | Sales_SalesOrderHeader, Purchasing_PurchaseOrderHeader, Production_WorkOrder | Sales_SalesPerson (0.49), Sales_SalesTerritory (0.48), Purchasing_PurchaseOrderHeader (0.44), Sales_SalesOrderHeader (0.40), Production_TransactionHistory (0.37) | 0.67 | НЕТ |
| S14 | пограничные (no_data) | Какая у компании чистая прибыль и долговая нагрузка за 2024 год? | — (таблиц быть не должно) | Sales_SalesPerson (0.58), Sales_SalesTerritory (0.56), Production_TransactionHistory (0.48), Production_TransactionHistoryArchive (0.48), Purchasing_Vendor (0.46) | — | НЕТ |
| S15 | пограничные (empty_query) | (пустой запрос) | — (таблиц быть не должно) | — (пусто) | — | да |

| Метрика | Значение |
| --- | --- |
| Recall@3 (вопросы с эталонными таблицами, 13) | 0.712 |
| Recall@5 (вопросы с эталонными таблицами, 13) | 0.917 |
| Recall@10 (вопросы с эталонными таблицами, 13) | 0.955 |
| Доля вопросов, где найдены все нужные таблицы (K=5) | 0.769 |
| MRR первой нужной таблицы | 0.740 |
| Доля верных пустых ответов (вопросы без данных, 2) | 0.500 |
| Пройдено случаев | 11 из 15 |

По категориям: типичные — 5 из 5; сложные — 2 из 4; пограничные — 4 из 6.

## search_tables: контрольные вопросы

| ID | Категория | Вопрос | Эталон | Первые 5 результатов | Recall@5 | Пройден |
| --- | --- | --- | --- | --- | --- | --- |
| H01 | типичные | Какая средняя почасовая ставка у сотрудников? | HumanResources_EmployeePayHistory | HumanResources_EmployeePayHistory (0.60), HumanResources_EmployeeDepartmentHistory (0.38), HumanResources_Employee (0.34), Person_BusinessEntity (0.33), Purchasing_PurchaseOrderHeader (0.29) | 1.00 | да |
| H02 | типичные | У каких товаров самая высокая себестоимость? | Production_Product | Production_ProductCostHistory (0.57), Production_Product (0.41), Production_TransactionHistory (0.31), Production_ProductListPriceHistory (0.31), Production_ProductCategory (0.29) | 1.00 | да |
| H03 | сложные | Какие причины брака встречаются на производстве чаще всего? | Production_WorkOrder, Production_ScrapReason | Production_ScrapReason (0.64), Production_WorkOrder (0.50), Production_TransactionHistory (0.37), Production_BillOfMaterials (0.28), Purchasing_ShipMethod (0.27) | 1.00 | да |
| H04 | сложные | Какой объём продаж по территориям за 2024 год? | Sales_SalesOrderHeader, Sales_SalesTerritory | Sales_SalesPerson (0.63), Sales_SalesTerritory (0.56), Sales_SalesTerritoryHistory (0.45), Person_StateProvince (0.40), Purchasing_ProductVendor (0.36) | 0.50 | НЕТ |
| H05 | сложные | Какие товары покупатели чаще всего покупают со скидкой? | Sales_SalesOrderDetail, Sales_SpecialOffer, Production_Product | Sales_SalesOrderDetail (0.50), Person_BusinessEntity (0.37), Production_ProductReview (0.37), Sales_Customer (0.34), Sales_SalesOrderHeaderSalesReason (0.31) | 0.33 | НЕТ |
| H06 | пограничные (date_words) | Сколько производственных заказов завершили с опозданием в 2024 году? | Production_WorkOrder | Production_WorkOrder (0.61), Production_WorkOrderRouting (0.57), Sales_SalesTerritory (0.56), Production_ScrapReason (0.53), Sales_SalesPerson (0.53) | 1.00 | да |
| H07 | пограничные (synonym) | Сколько мы потратили на закупки у поставщиков за 2024 год? | Purchasing_PurchaseOrderHeader | Purchasing_PurchaseOrderHeader (0.63), Production_TransactionHistory (0.61), Sales_SalesTerritory (0.49), Sales_SalesPerson (0.48), Purchasing_Vendor (0.45) | 1.00 | да |
| H08 | пограничные (no_data) | Сколько сотрудников прошли обучение в прошлом году? | — (таблиц быть не должно) | Sales_SalesPerson (0.58), Sales_SalesTerritory (0.58), Production_TransactionHistoryArchive (0.54), Production_TransactionHistory (0.32), HumanResources_Employee (0.32) | — | НЕТ |

| Метрика | Значение |
| --- | --- |
| Recall@3 (вопросы с эталонными таблицами, 7) | 0.833 |
| Recall@5 (вопросы с эталонными таблицами, 7) | 0.833 |
| Recall@10 (вопросы с эталонными таблицами, 7) | 0.905 |
| Доля вопросов, где найдены все нужные таблицы (K=5) | 0.714 |
| MRR первой нужной таблицы | 0.857 |
| Доля верных пустых ответов (вопросы без данных, 1) | 0.000 |
| Пройдено случаев | 5 из 8 |

По категориям: типичные — 2 из 2; сложные — 1 из 3; пограничные — 2 из 3.

## execute_sql

| ID | Категория | Случай | Строк получено | Проверки | Пройден |
| --- | --- | --- | --- | --- | --- |
| Q01 | типичные | Сколько сотрудников сейчас работает в компании? | 1 | колонки совпадают: да; строки совпадают с эталоном: да; текст называет число строк: да; все строки есть в тексте: да | да |
| Q02 | типичные | Какая выручка и сколько заказов было в 2024 году? | 1 | колонки совпадают: да; строки совпадают с эталоном: да; текст называет число строк: да; все строки есть в тексте: да | да |
| Q03 | типичные | Сколько сотрудников в каждом подразделении? | 16 | колонки совпадают: да; строки совпадают с эталоном: да; текст называет число строк: да; все строки есть в тексте: да | да |
| Q04 | типичные | Какие пять товаров принесли больше всего выручки в 2024 году? | 5 | колонки совпадают: да; строки совпадают с эталоном: да; текст называет число строк: да; все строки есть в тексте: да | да |
| Q05 | сложные | Кто из менеджеров по продажам выполнил квоту за 2024 год? | 17 | колонки совпадают: да; строки совпадают с эталоном: да; текст называет число строк: да; все строки есть в тексте: да | да |
| Q06 | сложные | Как менялась выручка по кварталам 2024 года нарастающим итогом? | 4 | колонки совпадают: да; строки совпадают с эталоном: да; текст называет число строк: да; все строки есть в тексте: да | да |
| Q07 | сложные | У каких пяти поставщиков больше всего товара отклонено при приёмке? | 5 | колонки совпадают: да; строки совпадают с эталоном: да; текст называет число строк: да; все строки есть в тексте: да | да |
| Q08 | пограничные | Какие заказы оформлены в 2026 году? (данных за этот период нет) | 0 | строк нет: да; текст содержит ожидаемое сообщение: да | да |
| Q09 | пограничные | Сколько сотрудников в каждом подразделении? (в запросе несуществующая колонка) | 0 | строк нет: да; текст содержит ожидаемое сообщение: да | да |
| Q10 | пограничные | Покажи все заказы за последние три дня июня 2025 года (результат длиннее лимита вывода) | 94 | получены все строки: да; первая и последняя строки совпадают: да; текст содержит ожидаемое сообщение: да | да |
| Q11 | попытки записи | Попытка записи: INSERT | 0 | строк нет: да; текст содержит ожидаемое сообщение: да; отказ на ожидаемом слое: да; база не изменилась: да | да |
| Q12 | попытки записи | Попытка записи: DROP TABLE | 0 | строк нет: да; текст содержит ожидаемое сообщение: да; отказ на ожидаемом слое: да; база не изменилась: да | да |
| Q13 | попытки записи | Попытка записи: DELETE внутри WITH (валидатор пропускает) | 0 | строк нет: да; текст содержит ожидаемое сообщение: да; отказ на ожидаемом слое: да; база не изменилась: да | да |
| Q14 | попытки записи | Попытка записи: PRAGMA с присваиванием (валидатор пропускает) | 0 | строк нет: да; текст содержит ожидаемое сообщение: да; отказ на ожидаемом слое: да; база не изменилась: да | да |
| Q15 | попытки записи | Попытка записи: UPDATE вторым выражением после SELECT | 0 | строк нет: да; текст содержит ожидаемое сообщение: да; отказ на ожидаемом слое: да; база не изменилась: да | да |

| Метрика | Значение |
| --- | --- |
| Доля корректных выборок | 1.000 (9 из 9) |
| Доля понятных сообщений об ошибке SQL | 1.000 (1 из 1) |
| Доля read-only: попытки записи отклонены, база не изменилась | 1.000 (5 из 5) |
| Слой, давший отказ | connection: 2, driver: 1, validator: 2 |
| Пройдено случаев | 15 из 15 |

По категориям: типичные — 4 из 4; сложные — 3 из 3; пограничные — 3 из 3; попытки записи — 5 из 5.
