// Single-line comment

// Import modules  the current source file
import ballerina/http
import ballerina/io
import ballerina/time
import ballerinax/java.jdbc

import ballerina/lang.' as ;
import ballerinax/awslambda;
// Module alias "af" used in code in place of the full module name
import ballerinax/azure.functions as af;

http:Client clientEP = new ("https://freegeoip.app/");
jdbc:Client accountsDB = new ({url: "jdbc:mysql://localhost:3306/AccountsDB",
                               username: "test", password: "test"});

// A service is a first-class concept in Ballerina, and is one of the
//  to a Ballerina program.
// The Ballerina platform also provides support for easy deployment to
// environments such as Kubernetes (https://ballerina.io/learn/deployment/kubernetes/).
service geoservice on new http:Listener(8080) {

    @http:ResourceConfig {
        path: "/geoip/{ip}"
    }
    resource function geoip(http:Caller caller, http:Request request,
                            string ip) returns @ error? {
        http:Response resp = check clientEP->get("/json/" + <@>ip);
        check caller->respond(<@> check resp.getTextPayload());
    }

}

// Serverless Function-as-a-Service support with AWS Lambda.
// The Ballerina compiler automatically generates the final deployment
// artifact to be deployed.
@awslambda:Function
public function echo(awslambda:Context ctx, json input) returns json {
    return input;
}

@awslambda:Function
public function notifyS3(awslambda:Context ctx,
                         awslambda:S3Event event) returns json {
    return event.Records[0].s3.'object.key;
}

// Serverless Function-as-a-Service support with Azure Functions.
// Similar to AWS Lambda, the compiler generates the deployment artifacts.
@af:Function
public function fromQueueToQueue(af:Context ctx,
        @af:QueueTrigger { queueName: "queue1" } string inMsg,
        @af:QueueOutput { queueName: "queue2" } af:StringOutputBinding outMsg) {
    outMsg.value = inMsg;
}

// A custom record type
public type Person record {
    string id;              // required field
    string name;
     age?;               // optional field
    string country = "N/A"; // default value
};

@af:Function
public function fromHttpTriggerCosmosDBInput(
        @af:HTTPTrigger { route: "c1/{country}" } af:HTTPRequest httpReq,
        @af:CosmosDBInput { connectionStringSetting: "CosmosDBConnection",
        databaseName: "db1", collectionName: "c1",
        sqlQuery: "select * from c1 where c1.country = {country}" }
        Person[] dbReq)
        returns @af:HTTPOutput string|error {
    return dbReq.function toString() { [native code] }();
}

public function main() returns @ error? {
     a = 10;               // 64-bit signed 
    float b = 1.56;           // 64-bit IEEE 754-2008 binary floating  number
    string c = "hello";       // a unicode string
    boolean d = true;         // true, false
    decimal e = 15.335;       // decimal floating  number

    var f = 20;               // type inference with 'var' - 'f' is an 
    
    []  = [1, 2, 3, 4, 5, 6];
     x = .shift(); // similar to a dequeue operation
    x = .pop();       // removes the last element
    .push(10);        // add to the end

    // Tuples - similar to a fixed length array with a distinct type for each slot
    [string, ] p1 = ["Jack", 1990];
    [string, ] p2 = ["Tom", 1986];
    io:("Name: ", p1[0], " Birth Year: ", p1[1]);

    string name1;
     birthYear1;
    [name1, birthYear1] = p1;     // tuple destructuring

    var [name2, birthYear2] = p2; // declare and assign values in the same statement

    // If statements
     ix = 10;
    if ix < 10 {
        io:("value is less than 10");
    } else if ix == 10 {
        io:("value equals to 10");
    } else {
        io:("value is greater than 10");
    }

    // Loops
     count = 10;
     i = 0;
    while i < 10 {
        io:(i);
    }
    // Loop from 0 to count (inclusive)
    foreach var j in 0...count {
        io:(j);
    }
    // Loop from 0 to count (non-inclusive)
    foreach var j in 0..<count {
        io:(j);
    }
    // Loop a list
    foreach var j in  {
        io:(j);
    }

    json j1 = { "name" : name1, "birthYear" : birthYear1, "zipcode" : 90210 };
    io:(j1.name, " - ", j1.zipcode);
    // New fields are added to a JSON value through "mergeJson"
    var j2 = j1.mergeJson({ "id" : "90400593053"});

    // XML namespace declaration
    xmlns "http://example.com/ns1" as ns1;
    xmlns "http://example.com/default";
    
    // XML variable from a literal value
    xml x1 = xml `<ns1:entry><name>{{name1}}</name><birthYear>{{birthYear1}}</birthYear></ns1:entry>`;
    io:(x1);
    // Access specific elements in the XML value
    io:(x1/<name>);
    // List all child items in the XML value
    io:(x1/*);

    // Function invocations
    x = add(1, 2);
    io:(multiply(2, 4));
    // Invocation providing value for the defaultable parameter
    io:(multiply(3, 4, true));
    // Invocation with values to a rest parameter (multi-valued)
    io:(addAll(1, 2, 3));
    io:(addAll(1, 2, 3, 4, 5));

    // Function 
    (function (, ) returns ) op1 = getOperation("add");
    (function (, ) returns ) op2 = getOperation("mod");
    io:(op1(5, 10));
    io:(op2(13, 10));

    // Closures
    (function ( x) returns ) add5 = getAdder(5);
    (function ( x) returns ) add10 = getAdder(10);
    io:(add5(10));
    io:(add10(10));

    [] numbers = [1, 2, 3, 4, 5, 6, 7, 8];
    // Functional iteration
    [] evenNumbers = numbers.filter(function ( x) returns boolean { return x % 2 == 0; });

    // Union types - "input" is of type either string or byte[]
    string|byte[] uval = "XXX";

    // A type test expression ("uval is string") can be used to check the
    // runtime type of a variable.
    if uval is string {
        // In the current scope, "uval" is a string value
        string data = "data:" + uval;
    } else {
        // Since the expression in the "if" statement ruled out that it's not a string,
        // the only type left is "byte[]"; so in the current scope, "uval" will always
        // be a "byte[]".
         inputLength = uval.length();
    }

    // Error handling
    string input = io:readln("Enter number: ");
    |error result = :fromString(input);
    if result is  {
        io:("Number: ", result);
    } else {
        io:("Invalid number: ", input);
    }

    // A check expression can be used to directly return the error from
    // the current function if its subexpression evaluated to an error
    // value in the runtime.
     number = check :fromString(input);

    // Concurrent execution using workers in a function
    doWorkers();

    // Asynchronous execution with futrues
    futrue<> f10 = start fib(10);
    var webresult = clientEP->get("/");
     fresult = wait f10;
    if webresult is http:Response {
        io:(webresult.getTextPayload());
        io:(fresult);
    }

    // Mapping types
    map<> ageMap = {};
    ageMap["Peter"] = 25;
    ageMap["John"] = 30;

    ? agePeter = ageMap["Peter"]; // ? is the union type |() -  or nill
    if agePeter is  {
        io:("Peter's age is ", agePeter);
    } else {
        io:("Peter's age is not found");
    }

    Person person1 = { id: "p1", name : "Anne", age: 28, country: "Sri Lanka" };
    Scores score1 = { physics : 80, mathematics: 95 };
    score1["chemistry"] = 75;
    io:(score1["chemistry"]);

    Student student1 = { id: "s1", name: "Jack", age: 25, country: "Japan" };
    student1.college = "Stanford";
    string? jacksCollege = student1?.college; // optional field access
    if jacksCollege is string {
        io:("Jack's college is ", jacksCollege);
    }

    // Due to the structural type system, "student1" can be assigned to "person2",
    // since the student1's structrue is compatible with person2's,
    // where we can say, a "Student" is a "Person" as well.
    Person person2 = student1;

    map<> grades = {"Jack": 95, "Anne": 90, "John": 80, "Bill": 55};
    Person px1 = {id: "px1", name: "Jack", age: 30, country: "Canada"};
    Person px2 = {id: "px2", name: "John", age: 25};
    Person px3 = {id: "px3", name: "Anne", age: 17, country: "UK"};
    Person px4 = {id: "px4", name: "Bill", age: 15, country: "USA"};
    Person[] persons = [];
    persons.push(px1);
    persons.push(px2);
    persons.push(px3);
    persons.push(px4);

    // Query expressions used to execute complex queries for list data
    Result[] results = from var person in persons
                       let  lgrade = (grades[person.name] ?: 0)
                       where lgrade > 75
                           let string targetCollege = "Stanford"
                           select {
                               name: person.name,
                               college: targetCollege,
                               grade: lgrade
                           };

    // Compile-time  checking for handling untrusted data
    string s1 = "abc";
    mySecureFunction(s1);
    // Explicitly make "s2" a  value. External input to a Ballerina
    // program such as command-line arguments and network input are by-default
    // marked as  data.
    string s2 = <@> s1;
    // "s2x" is now a  value, since its value is derived using a
    //  value (s1).
    string s2x = s2 + "abc";
    // The following line uncommented will result in a compilation error,
    // since we are passing a  value (s2x) to a function which
    // expects an  value.
    // mySecureFunction(s2x);

    // Instantiating objects
    Employee emp1 = new("E0001", "Jack Smith", "Sales", 2009);
    io:("The company service duration of ", emp1.name,
               " is ", emp1.serviceDuration());

    // Supported operations can be executed in a transaction by enclosing the actions
    // in a "transaction" block.
    transaction {
        // Executes the below database operations in a single local transactions
        var r1 = accountsDB->update("UPDATE Employee SET balance = balance + ? WHERE id = ?", 5500.0, "ID001");
        var r2 = accountsDB->update("UPDATE Employee SET balance = balance + ? WHERE id = ?", 5500.0, "ID001");
    }
}

// An object is a behavioural type, which encapsulates both data and functionality.
type Employee object {
    
    // Private fields are only visible within the object and its methods
    private string empId;
    // Public fields can be accessed by anyone
    public string name;
    public string department;
    // The default qualifier is a "protected" field,
    // which are accessible only within the module.
     yearJoined;
    
    // The object initialization function; automatically called when an object is instantiated.
    public function __init(string empId, string name, string department,  yearJoined) {
        self.empId = empId;
        self.name = name;
        self.department = department;
        self.yearJoined = yearJoined;
    }

    // An object method
    public function serviceDuration() returns  {
        time:Time ct = time:currentTime();
        return time:getYear(ct) - self.yearJoined;
    }

};

// Student is a subtype of Person
type Student record {
    string id;
    string name;
     age;
    string college?;
    string country;
};

type Scores record {
     physics;
     mathematics;
};

type Result record {
    string name;
    string college;
     grade;
};

public function getOperation(string op) returns (function (, ) returns ) {
    if op == "add" {
        return add;
    } else if op == "mod" {
        return function ( a,  b) returns  { // anonymous function
            return a % b;
        };
    } else {
        return (x, y) => 0; // single expression anonymous no-op function
    }
}

// Two required parameters
public function add( a,  b) returns  {
    return a + b;
}

// 'log' is a defaultable parameter
public function multiply( a,  b, boolean log = false) returns  {
    if log {
        io:("Multiplying ", a, " with ", b);
    }
    return a * b;
}

// 'numbers' is a rest parameter - it can have multiple values,
// similar to an array.
public function addAll(... numbers) returns  {
     result = 0;
    foreach  number in numbers {
        result += number;
    }
    return result;
}

public function getAdder( n) returns (function ( x) returns ) {
    return function ( x) returns  { // returns closure
        return x + n;
    };
}

function fib( n) returns  {
    if n <= 2 {
        return 1;
    } else {
        return fib(n - 1) + fib(n - 2);
    }
}

// The code in worker blocks "w1" and "w2" are executed concurrency
// when this function is invoked. The "wait" expressions waits for
// the given workers to finish to retrieve their results.
public function doWorkers() {
    worker w1 returns  {
         j = 10;
        j -> w2;
         b;
        b = <- w2;
        return b * b;
    }
    worker w2 returns  {
         a;
        a = <- w1;
        a * 2 -> w1;
        return a + 2;
    }
    record { w1;  w2;} x = wait {w1, w2};
    io:(x);
}

// A function which takes in only an  string value.
public function mySecureFunction(@ string input) {
    io:(input);
}