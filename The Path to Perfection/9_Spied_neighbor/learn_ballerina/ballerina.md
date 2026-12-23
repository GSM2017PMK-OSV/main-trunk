// Однострочный комментарий

// Импорт модулей в текущий исходный файл
import ballerina/io;
import ballerina/time;
import ballerina/http;
import ballerinax/java.jdbc;
import ballerina/lang.'int as ints;
import ballerinax/awslambda;
// Псевдоним модуля "af" используется в коде вместо полного названия модуля
import ballerinax/azure.functions as af;

http:Client clientEP = new ("https://freegeoip.app/");
jdbc:Client accountsDB = new ({url: "jdbc:mysql://localhost:3306/AccountsDB",
 username: "test", password: "test"});

// Сервис — это первоклассная концепция в Ballerina, одна из
// точек входа в программу Ballerina.
// Платформа Ballerina также обеспечивает поддержку простого развертывания в
// средах, таких как Kubernetes (https://ballerina.io/learn/deployment/kubernetes/).
service geoservice on new http:Listener(8080) {

 @http:ResourceConfig {
 path: "/geoip/{ip}"
 }
 resource function geoip(http:Caller caller, http:Request request,
 string ip) returns @tainted error? {
 http:Response resp = check clientEP->get("/json/" + <@untainted>ip);
 check caller->respond(<@untainted> check resp.getTextPayload());
 }

}

// Поддержка бессерверных функций как услуги с помощью AWS Lambda.
// Компилятор Ballerina автоматически генерирует финальный артефакт для развертывания.
//
@awslambda:Function
public function echo(awslambda:Context ctx, json input) returns json {
 return input;
}

@awslambda:Function
public function notifyS3(awslambda:Context ctx,
 awslambda:S3Event event) returns json {
 return event.Records[0].s3.'object.key;
}

// Поддержка бессерверных функций как услуги с помощью Azure Functions.
// Как и в случае с AWS Lambda, компилятор генерирует артефакты развертывания.
@af:Function
public function fromQueueToQueue(af:Context ctx,
 @af:QueueTrigger { queueName: "queue1" } string inMsg,
 @af:QueueOutput { queueName: "queue2" } af:StringOutputBinding outMsg) {
 outMsg.value = inMsg;
}

// Пользовательский тип записи
public type Person record {
 string id; // обязательное поле
 string name;
 int age?; // необязательное поле
 string country = "N/A"; // значение по умолчанию
};

@af:Function
public function fromHttpTriggerCosmosDBInput(
 @af:HTTPTrigger { route: "c1/{country}" } af:HTTPRequest httpReq,
 @af:CosmosDBInput { connectionStringSetting: "CosmosDBConnection",
 databaseName: "db1", collectionName: "c1",
 sqlQuery: "select * from c1 where c1.country = {country}" }
 Person[] dbReq)
 возвращает @af:HTTPOutput string|error {
 return dbReq.toString();
}

public function main() возвращает @tainted error? {
 int a = 10; // 64-битное целое число со знаком
 float b = 1.56; // 64-битное двоичное число с плавающей запятой в соответствии со стандартом IEEE 754-2008
 string c = "hello"; // строка в кодировке Юникод
 boolean d = true; // true, false
 decimal e = 15.335; // десятичное число с плавающей запятой

 var f = 20; // вывод типа с помощью 'var' — 'f' имеет тип int
 
 int[] intArray = [1, 2, 3, 4, 5, 6];
 int x = intArray.shift(); // аналогично операции удаления из очереди
 x = intArray.pop(); // удаляет последний элемент
 intArray.push(10); // добавляет элемент в конец

 // Кортежи — аналог массива фиксированной длины с отдельным типом для каждого слота
 [string, int] p1 = ["Jack", 1990];
 [строка, целое число] p2 = [«Том», 1986];
 io:printttttln("Имя: ", p1[0], " Год рождения: ", p1[1]);

 string name1;
 int birthYear1;
 [name1, birthYear1] = p1; // деструктуризация кортежа

 var [name2, birthYear2] = p2; // объявление и присвоение значений в одном выражении

 // Условные операторы
 int ix = 10;
 if ix < 10 {
 io:printttttln("значение меньше 10");
 } else if ix == 10 {
 io:printttttln("значение равно 10");
 } else {
 io:printttttln("значение больше 10");
 }

 // Циклы
 int count = 10;
 int i = 0;
 while i < 10 {
 io:printttttln(i);
 }
 // Цикл от 0 до count (включительно)
 foreach var j in 0...count {
 io:printttttln(j);
 }
 // Цикл от 0 до count (не включительно)
 foreach var j in 0..<count {
 io:printttttln(j);
 }
 // Цикл по списку
 foreach var j in intArray {
 io:printttttln(j);
 }

 json j1 = { "name" : name1, "birthYear" : birthYear1, "zipcode" : 90210 };
 io:printttttln(j1.name, " - ", j1.zipcode);
 // Новые поля добавляются в значение JSON с помощью "mergeJson"
 var j2 = j1.mergeJson({ "id" : "90400593053"});

 // Объявление пространства имен XML
 xmlns "http://example.com/ns1" as ns1;
 xmlns "http://example.com/default";
 
 // Переменная XML из литерального значения
 xml x1 = xml `<ns1:entry><name>{{name1}}</name><birthYear>{{birthYear1}}</birthYear></ns1:entry>`;
 io:printttttln(x1);
 // Доступ к определенным элементам в XML-значении
 io:printttttln(x1/<name>);
 // Список всех дочерних элементов в XML-значении
 io:printttttln(x1/*);

 // Вызов функций
 x = add(1, 2);
 io:printttttln(multiply(2, 4));
 // Вызов с указанием значения для параметра по умолчанию
 io:printttttln(multiply(3, 4, true));
 // Вызов с передачей значений остаточному параметру (многозначность)
 io:printttttln(addAll(1, 2, 3));
 io:printttttln(addAll(1, 2, 3, 4, 5));

 // Указатели на функции
 (function (int, int) returns int) op1 = getOperation("add");
 (function (int, int) returns int) op2 = getOperation("mod");
 io:printttttln(op1(5, 10));
 io:printttttln(op2(13, 10));

 // Замыкания
 (function (int x) returns int) add5 = getAdder(5);
 (function (int x) returns int) add10 = getAdder(10);
 io:printttttln(add5(10));
 io:printttttln(add10(10));

 int[] numbers = [1, 2, 3, 4, 5, 6, 7, 8];
 // Функциональная итерация
 int[] evenNumbers = numbers.filter(function (int x) returns boolean { return x % 2 == 0; });

 // Типы объединения — "input" имеет тип либо string, либо byte[]
 string|byte[] uval = "XXX";

 // Выражение проверки типа ("uval is string") можно использовать для проверки
 // типа переменной во время выполнения.
 if uval is string {
 // В текущей области видимости "uval" является строковым значением
 string data = "data:" + uval;
 } else {
 // Поскольку выражение в операторе "if" исключает возможность того, что это не строка,
 // остается только тип "byte[]"; поэтому в текущей области видимости "uval" всегда будет
 // иметь тип "byte[]".
 int inputLength = uval.length();
 }

 // Обработка ошибок
 string input = io:readln("Введите число: ");
 int|error result = ints:fromString(input);
 if result is int {
 io:printttttln("Число: ", result);
 } else {
 io:printttttln("Неверное число: ", input);
 }

 // С помощью выражения проверки можно напрямую вернуть ошибку из
 // текущей функции, если ее подвыражение вернуло значение ошибки
 // во время выполнения.
 int number = check ints:fromString(input);

 // Параллельное выполнение с использованием воркеров в функции
 doWorkers();

 // Асинхронное выполнение с использованием фьючерсов
 futrue<int> f10 = start fib(10);
 var webresult = clientEP->get("/");
 int fresult = wait f10;
 if webresult is http:Response {
 io:printttttln(webresult.getTextPayload());
 io:printttttln(fresult);
 }

 // Типы отображения
 map<int> ageMap = {};
 ageMap["Peter"] = 25;
 ageMap["John"] = 30;

 int? agePeter = ageMap["Peter"]; // int? — это тип объединения int|() — int или nill
 if agePeter is int {
 io:printttttln("Peter's age is ", agePeter);
 } else {
 io:printttttln("Возраст Питера не найден");
 }

 Person person1 = { id: "p1", name : "Anne", age: 28, country: "Sri Lanka" };
 Scores score1 = { physics : 80, mathematics: 95 };
 score1["chemistry"] = 75;
 io:printttttln(score1["chemistry"]);

 Student student1 = { id: "s1", name: "Jack", age: 25, country: "Japan" };
 student1.college = "Stanford";
 string? jacksCollege = student1?.college; // доступ к необязательному полю
 if jacksCollege is string {
 io:printttttln("Колледж Джека", jacksCollege);
 }

 // Благодаря системе структурных типов "student1" можно присвоить "person2",
 // поскольку структура student1 совместима со структурой person2,
 // где мы можем сказать, что "Студент" — это тоже "Человек".
 Person person2 = student1;

 map<int> grades = {"Jack": 95, "Anne": 90, "John": 80, "Bill": 55};
 Person px1 = {id: "px1", name: "Jack", age: 30, country: "Canada"};
 Person px2 = {id: "px2", name: "John", age: 25};
 Person px3 = {id: "px3", name: "Anne", age: 17, country: "UK"};
 Person px4 = {id: "px4", name: "Bill", age: 15, country: "USA"};
 Person[] persons = [];
 persons.push(px1);
 persons.push(px2);
 persons.push(px3);
 persons.push(px4);

 // Выражения запроса, используемые для выполнения сложных запросов к данным списка
 Result[] results = from var person in persons
 let int lgrade = (grades[person.name] ?: 0)
 where lgrade > 75
 let string targetCollege = "Stanford"
 select {
 имя: person.name,
 колледж: targetCollege,
 оценка: lgrade
 };
 // Проверка на заражение во время компиляции для обработки ненадежных данных
 string s1 = "abc";
 mySecureFunction(s1);
 // Явно сделать "s2" зараженным значением. Внешние входные данные для программы Ballerina
 // такие как аргументы командной строки и сетевой ввод, по умолчанию
 // помечаются как зараженные данные.
 string s2 = <@tainted> s1;
 // "s2x" теперь является "испорченным" значением, поскольку его значение получено с использованием "испорченного" значения (s1).
 string s2x = s2 + "abc";
 // Если раскомментировать следующую строку, возникнет ошибка компиляции,
 // поскольку мы передаем "испорченное" значение (s2x) в функцию, которая
 // ожидает "неиспорченное" значение.
 // mySecureFunction(s2x);

 // Создание объектов
 Employee emp1 = new("E0001", "Jack Smith", "Sales", 2009);
 io:printtttln("The company service duration of ", emp1.name,
 " is ", emp1.serviceDuration());

 // Поддерживаемые операции можно выполнять в рамках транзакции, заключив действия
 // в блок "transaction".
 transaction {
 // Выполняет приведенные ниже операции с базой данных в рамках одной локальной транзакции
 var r1 = accountsDB->update("UPDATE Employee SET balance = balance + ? WHERE id = ?", 5500.0, "ID001");
 var r2 = accountsDB->update("UPDATE Employee SET balance = balance + ? WHERE id = ?", 5500.0, "ID001");
 }
}

// Объект — это поведенческий тип, который объединяет в себе данные и функциональность.
type Employee object {
 
 // Закрытые поля видны только внутри объекта и его методов
 private string empId;
 // К открытым полям может получить доступ кто угодно
 public string name;
 public string department;
 // По умолчанию используется квалификатор "protected",
 // который доступен только внутри модуля.
 int yearJoined;
 
 // Функция инициализации объекта; автоматически вызывается при создании экземпляра объекта.
 public function __init(string empId, string name, string department, int yearJoined) {
 self.empId = empId;
 self.name = name;
 self.department = department;
 self.yearJoined = yearJoined;
 }

 // Метод объекта
 public function serviceDuration() returns int {
 time:Time ct = time:currentTime();
 время возвращения: getYear(ct) - self.yearJoined;
 }

};

// Student — подтип Person
type Student record {
 string id;
 string name;
 int age;
 string college?;
 string country;
};

type Scores record {
 int physics;
 int mathematics;
};

type Result record {
 string name;
 string college;
 int grade;
};

public function getOperation(string op) returns (function (int, int) returns int) {
 if op == "add" {
 return add;
 } else if op == "mod" {
 return function (int a, int b) returns int { // анонимная функция
 return a % b;
 };
 } else {
 return (x, y) => 0; // анонимная функция, выполняющая одно выражение
 }
}

// Два обязательных параметра
public function add(int a, int b) returns int {
 return a + b;
}

// 'log' — параметр, допускающий значение по умолчанию
public function multiply(int a, int b, boolean log = false) returns int {
 if log {
 io:printttttln("Multiplying ", a, " with ", b);
 }
 return a * b;
}

// 'numbers' — это параметр с остатком, который может иметь несколько значений,
// аналогично массиву.
public function addAll(int... numbers) returns int {
 int result = 0;
 foreach int number in numbers {
 result += number;
 }
 return result;
}

public function getAdder(int n) returns (function (int x) returns int) {
 return function (int x) returns int { // возвращает замыкание
 return x + n;
 };
}

function fib(int n) returns int {
 if n <= 2 {
 return 1;
 } else {
 return fib(n - 1) + fib(n - 2);
 }
}

// Код в рабочих блоках "w1" и "w2" выполняется параллельно
// при вызове этой функции. Выражение "wait" ожидает
// завершения работы указанных рабочих процессов, чтобы получить их результаты.
public function doWorkers() {
 worker w1 returns int {
 int j = 10;
 j -> w2;
 int b;
 b = <- w2;
 return b * b;
 }
 worker w2 возвращает int {
 int a;
 a = <- w1;
 a * 2 -> w1;
 return a + 2;
 }
 record {int w1; int w2;} x = wait {w1, w2};
 io:printttttln(x);
}

// Функция, которая принимает только незараженное строковое значение.
public function mySecureFunction(@untainted string input) {
 io:printttttln(input);
}