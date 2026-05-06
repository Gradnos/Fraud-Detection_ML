# IEEE Fraud Detection ML

ეს არის kaggle-ს [კონკურსის](https://www.kaggle.com/competitions/ieee-fraud-detection) კოდი სადაც მოდელის დავალებაა ტრანზაქციებში fraud-ის ამოცნობა.

### მიდგომა
ამ პრობლემის გადასაჭრელად მე ვცდი სამ მოდელს: XGBoost, AdaBoost და RandomForest. სხვადასხვანაირად დამუშავებულ მონაცემებს გადავცემ ყოველ მოდელს, hyperparameter-ებს ვირჩევ random search-ით. ექსპერიმენტებს ვტრეკავ MLflow + DagsHub-ით და საუკეთესოს ამოვირჩევ kaggle-ზე ასატვირთად.

მთავარი მეტრიკა kaggle-ზე არის **ROC-AUC** და მის ოპტიმიზაციას ვეცდები. ამის ერთ-ერთი მიზეზია რომ მონაცემები დაუბალანსებელია.

#### სტრუქტურა
- `model_experiment_{model_name}.ipynb` - მთავარი ნაწილი ხდება ამ ფაილებში სადაც Cleaning, Feature Engineering, Feature Selection და Training-ის სხვადასხვა მიდგომებს ვტესტავ. ყოველ notebook-ში ორი ექსპერიმენტი მაქვს  პირველი მარტივი მიდგომით, მეორე გაუმჯობესებული pipeline-ით.
- `model_inference.ipynb` - ამ ფაილში იქნება საბოლოო test set-ზე პროგნოზი, საუკეთესო მოდელის გამოყენებით (MLflow registry-დან ჩატვირთული) და ავტვირთავ kaggle-ზე.
- `README.md` - ქართულ ენაზე აღწერილი პროექტი და ექსპერიმენტების შედეგები.

#### მონაცემების მიმოხილვა (პლოტები)
სანამ მოდელებს დავიწყებდი რამდენიმე პლოტი გავაკეთე EDA-სთვის:

1. **`isFraud` დისტრიბუცია**  570K არაფრაუდული ტრანზაქცია და 20K ფრაუდული, ანუ კლასი 1 ძალიან ცოტაა. ეს გვიდასტურებს, რომ accuracy არ ვარგა და უნდა გამოვიყენო AUC.
2. **`TransactionAmt` დისტრიბუცია (log scale)**  ტრანზაქციების უმეტესობა 10-300 დიაპაზონშია, მაგრამ კუდი დიდია (10K-მდე). ეს ნიშნავს რომ ეს featyre skewed არის.
3. **`card1` vs `isFraud`**  ტოპ-20 ყველაზე ხშირი ბარათიდან ერთ-ერთ ბარათს (`9633`) საშუალო fraud rate საკმაოდ დიდი აქვს, ხოლო სხვების უმეტესობას არც ისე. ეს აჩვენებს რომ `card1` ძალიან ინფორმაციული ცვლადია, რადგან კონკრეტული ბარათები ხშირად არიან fraud-ები.

## ექსპერიმენტები

1. ### **XGBoost საბაზისო**
    #### **მიმოხილვა** 
    პირველი ექსპერიმენტი XGBoost ტაბულარულ მონაცემებში ხშირად საუკეთესოდ მუშაობს. სატესტოდ მარტივი pipeline დავწერე რომ შემდეგ მისი გაუმჯობესება გავაკეთო.
    #### **Feature Engineering**
    `FraudCleaner` სვეტებს, რომლებშიც NaN-ების წილი threshold-ს (0.75-0.9) აღემატებოდა, ვაგდებდი. რიცხვით სვეტებში NaN-ებს ვცვლიდი `-999`-ით, კატეგორიულებში კი `"missing"`-ით.
    #### **Feature Selection**
    `FeatureSelector` უბრალოდ პირველ `top_k` სვეტს იღებდა. ეს არ არის კარგი მაგრამ სატესტოდ გავატეთე.
    #### **Training**
    XGBoost random search 10 იტერაციით სხვადასხვა პარამეტრებით.
    #### **შედეგი და დასკვნა**
    საუკეთესო val AUC ~0.97 მიიღო `max_depth=12, n_estimators=800` კონფიგურაციამ, მაგრამ **train AUC 1.0000 იყო და overfitting-ია**. უფრო ნორმალური run-ები იყო ~0.95 val AUC train ~0.97-ით, რაც ბევრად უკეთესი generalization-ის ნიშანია.

2. ### **XGBoost  გაუმჯობესებული**
    #### **მიმოხილვა** 
    წინა ექსპერიმენტის სუსტი მხარეების გასწორება: უფრო მოქნილი imputation, კატეგორიულებისთვის ალტერნატივა ordinal-ის გარდა და feature selection-ი სტატისტიკაზე დაფუძნებული.
    #### **Feature Engineering**
    `FraudCleaner` განვაახლე  `num_strategy` შემიძლია ვირჩიო `'constant'` (-999) ან `'median'`, `cat_strategy` კი `'constant'` ("missing") ან `'mode'`. ეს დავამატე hyperparameter-ის ძებნაშიც.
    `FraudEncoder`  ორი ვარიანტი: `'ordinal'` (`OrdinalEncoder`-ით, `handle_unknown='use_encoded_value'`) და `'frequency'` encoding (კატეგორია → მისი frequency train-ში). frequency encoding განსაკუთრებით სასარგებლოა high-cardinality ID-ისებური სვეტებისთვის როგორიც card1.
    #### **Feature Selection**
    `FeatureSelector` ახლა იყენებს `SelectKBest(score_func=f_classif, k=top_k)`  ანუ ვირჩევ feature-ებს target-თან კავშირის მიხედვით, არა პოზიციით. ეს იყო ყველაზე მნიშვნელოვანი ცვლილება.
    #### **Training**
    იგივე ტრანინგი რანდომ ჰიპერპარამეტრებით, რაც ყველგან.
    #### **შედეგი და დასკვნა**
    ამ pipeline-ის version 10 აღმოჩნდა საუკეთესო და სწორედ ეს ჩავტვირთე kaggle-ზე  **საჯარო leaderboard-ზე ~0.9 AUC მომცა**. დასკვნა: SelectKBest-ით feature selection-მა და frequency encoding-ის დამატებამ წინსვლა მომიტანა. overfitting ნაკლებად ხდება, რადგან არარელევანტური feature-ბი გადავარდება.

3. ### **AdaBoost  საბაზისო pipeline**
    #### **მიმოხილვა**
    AdaBoost ვცადე XGBoost-თან შესადარებლად  ის სუსტ learner-ებს თანმიმდევრულად სწავლობს და მცდარ მაგალითებზე წონებს ცვლის. მოლოდინი მქონდა რომ XGBoost-ზე უარესი იქნებოდა (boosting-ის უფრო ძველი ვარიანტი, არ აქვს regularization).
    #### **Feature Engineering**
    იგივე `FraudCleaner` და `FraudEncoder` რაც XGBoost-ის პირველ ექსპერიმენტში  constant imputation, ordinal encoding.
    #### **Feature Selection**
    იგივე  პოზიციით პირველი `top_k` სვეტი.
    #### **Training**
    იგივე ტრანინგი რანდომ ჰიპერპარამეტრებით, რაც ყველგან.
    #### **შედეგი და დასკვნა**
    საუკეთესო val AUC **~0.88** , train AUC ~0.88  ანუ overfitting პრაქტიკულად არ არის, მაგრამ საუკეთესო შედეგი დაბალია. AdaBoost აშკარად სუსტია XGBoost-ზე ამ ამოცანაზე.

4. ### **AdaBoost  გაუმჯობესებული pipeline**
    #### **მიმოხილვა**
    იგივე გაუმჯობესებული preprocessing რაც XGBoost-ის მე-2 ექსპერიმენტში გამოვიყენე.
    #### **Feature Engineering**
    იგივე `FraudCleaner` და `FraudEncoder` რაც XGBoost-ის პირველ ექსპერიმენტში  constant imputation, ordinal encoding.
    #### **Feature Selection**
    იგივე  პოზიციით პირველი `top_k` სვეტი.
    #### **Training**
    იგივე ტრანინგი რანდომ ჰიპერპარამეტრებით, რაც ყველგან.
    #### **შედეგი და დასკვნა**
    შედეგი **გაუარესდა**  val AUC ~0.80-0.83 დიაპაზონში მოექცა (vs წინა ~0.83-0.88). მთავარი მიზეზი ალბათ ის არის, რომ default decision stump (`max_depth=1`) ამდენად კომპლექსური ფიჩერების სივრცეში ძალიან სუსტია. ანუ აქ უკეთესი preprocessing-ი ვერ ანაზღაურებს იმას, რომ base learner ძალიან მარტივია. დასკვნა: AdaBoost-ში base estimator-ის სიღრმე უფრო კრიტიკულია ვიდრე preprocessing-ის ნიუანსები.

5. ### **RandomForest  საბაზისო pipeline**
    #### **მიმოხილვა**
    შედარებისთვის bagging-ის წარმომადგენელი მინდოდა მცადა. ხეები პარალელურად სწავლობენ, ხმის მიცემით აერთიანებენ პროგნოზებს  boosting-ისგან  განსხვავებული მიდგომა.
    #### **Feature Engineering**
    იგივე `FraudCleaner`, `FraudEncoder` (ordinal, constant imputation).
    #### **Feature Selection**
    იგივე  პოზიციით პირველი `top_k`.
    #### **Training**
    იგივე ტრანინგი რანდომ ჰიპერპარამეტრებით, რაც ყველგან.
    #### **შედეგი და დასკვნა**
    საუკეთესო val AUC მხოლოდ **~0.8386**, ხოლო ცუდი run-ი ~0.5980-მდე ჩამოვიდა (თითქმის შემთხვევითი ცდას ემთხვევა). train AUC და val AUC თითქმის ერთიდაიგივე იყო ყველა run-ში  ეს ნათელი **underfitting-ია** და მოდელისკომპლექსურობის ნაკლებობა. მთავარი შეცდომა ის იყო, რომ `max_depth`-ი 5-ზე ვერ გადადიოდა, ხოლო ამდენი feature-სთვის ეს არასაკმარისია.

## საბოლოო შედეგი

საბოლოოდ ავირჩიე **XGBoost  Better Features pipeline (version 10)**, რომელმაც kaggle-ზე საჯარო leaderboard-ზე **~0.9 AUC** დადო. მოდელი MLflow registry-დან ვტვირთავდი `model_inference.ipynb`-ში test set-ზე პროგნოზებისთვის.

ექსპერიმენტებიდან მთავარი დასკვნები:

- **XGBoost ნათლად საუკეთესოა** ამ ამოცანაზე  ~0.95 val AUC vs AdaBoost-ის ~0.88 vs RandomForest-ის ~0.84. 
- **Frequency encoding** card1-ის და სხვა high-cardinality სვეტებისთვის უკეთეს გენერალიზაციას იძლევა, ვიდრე ordinal encoding (რომელიც ხელოვნური წესრიგით აზიანებს მოდელს).
- **AdaBoost-სა და RandomForest-ში მოდელის სტრუქტურის არჩევანი (base estimator-ის სიღრმე, `max_depth`) უფრო კრიტიკულია ვიდრე preprocessing-ი**  გაუმჯობესებული preprocessing-ი ვერ შველის თუ მოდელი თავისთავად underfitting-ში ჯდება.
- imbalanced ამოცანაზე AUC იყო სწორი არჩევანი  accuracy შეცდომაში შემიყვანდა (95% accuracy შეიძლება მიიღო ისე, რომ მოდელი არც ერთ fraud-ს არ ცნობდეს).