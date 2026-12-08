var __create = Object.create;
var __defProp = Object.defineProperty;
var __getOwnPropDesc = Object.getOwnPropertyDescriptor;
var __getOwnPropNames = Object.getOwnPropertyNames;
var __getProtoOf = Object.getPrototypeOf;
var __hasOwnProp = Object.prototype.hasOwnProperty;
var __commonJS = (cb, mod) => function __require() {
  try {
    return mod || (0, cb[__getOwnPropNames(cb)[0]])((mod = { exports: {} }).exports, mod), mod.exports;
  } catch (e) {
    throw mod = 0, e;
  }
};
var __copyProps = (to, from, except, desc) => {
  if (from && typeof from === "object" || typeof from === "function") {
    for (let key of __getOwnPropNames(from))
      if (!__hasOwnProp.call(to, key) && key !== except)
        __defProp(to, key, { get: () => from[key], enumerable: !(desc = __getOwnPropDesc(from, key)) || desc.enumerable });
  }
  return to;
};
var __toESM = (mod, isNodeMode, target) => (target = mod != null ? __create(__getProtoOf(mod)) : {}, __copyProps(
  // If the importer is in node compatibility mode or this is not an ESM
  // file that has been converted to a CommonJS file using a Babel-
  // compatible transform (i.e. "__esModule" has not been set), then set
  // "default" to the CommonJS "module.exports" for node compatibility.
  isNodeMode || !mod || !mod.__esModule ? __defProp(target, "default", { value: mod, enumerable: true }) : target,
  mod
));

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/compile/codegen/code.js
var require_code = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/compile/codegen/code.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    exports.regexpCode = exports.getEsmExportName = exports.getProperty = exports.safeStringify = exports.stringify = exports.strConcat = exports.addCodeArg = exports.str = exports._ = exports.nil = exports._Code = exports.Name = exports.IDENTIFIER = exports._CodeOrName = void 0;
    var _CodeOrName = class {
    };
    exports._CodeOrName = _CodeOrName;
    exports.IDENTIFIER = /^[a-z$_][a-z$_0-9]*$/i;
    var Name = class extends _CodeOrName {
      constructor(s) {
        super();
        if (!exports.IDENTIFIER.test(s))
          throw new Error("CodeGen: name must be a valid identifier");
        this.str = s;
      }
      toString() {
        return this.str;
      }
      emptyStr() {
        return false;
      }
      get names() {
        return { [this.str]: 1 };
      }
    };
    exports.Name = Name;
    var _Code = class extends _CodeOrName {
      constructor(code) {
        super();
        this._items = typeof code === "string" ? [code] : code;
      }
      toString() {
        return this.str;
      }
      emptyStr() {
        if (this._items.length > 1)
          return false;
        const item = this._items[0];
        return item === "" || item === '""';
      }
      get str() {
        var _a;
        return (_a = this._str) !== null && _a !== void 0 ? _a : this._str = this._items.reduce((s, c) => `${s}${c}`, "");
      }
      get names() {
        var _a;
        return (_a = this._names) !== null && _a !== void 0 ? _a : this._names = this._items.reduce((names, c) => {
          if (c instanceof Name)
            names[c.str] = (names[c.str] || 0) + 1;
          return names;
        }, {});
      }
    };
    exports._Code = _Code;
    exports.nil = new _Code("");
    function _(strs, ...args) {
      const code = [strs[0]];
      let i = 0;
      while (i < args.length) {
        addCodeArg(code, args[i]);
        code.push(strs[++i]);
      }
      return new _Code(code);
    }
    exports._ = _;
    var plus = new _Code("+");
    function str(strs, ...args) {
      const expr = [safeStringify(strs[0])];
      let i = 0;
      while (i < args.length) {
        expr.push(plus);
        addCodeArg(expr, args[i]);
        expr.push(plus, safeStringify(strs[++i]));
      }
      optimize(expr);
      return new _Code(expr);
    }
    exports.str = str;
    function addCodeArg(code, arg) {
      if (arg instanceof _Code)
        code.push(...arg._items);
      else if (arg instanceof Name)
        code.push(arg);
      else
        code.push(interpolate(arg));
    }
    exports.addCodeArg = addCodeArg;
    function optimize(expr) {
      let i = 1;
      while (i < expr.length - 1) {
        if (expr[i] === plus) {
          const res = mergeExprItems(expr[i - 1], expr[i + 1]);
          if (res !== void 0) {
            expr.splice(i - 1, 3, res);
            continue;
          }
          expr[i++] = "+";
        }
        i++;
      }
    }
    function mergeExprItems(a, b) {
      if (b === '""')
        return a;
      if (a === '""')
        return b;
      if (typeof a == "string") {
        if (b instanceof Name || a[a.length - 1] !== '"')
          return;
        if (typeof b != "string")
          return `${a.slice(0, -1)}${b}"`;
        if (b[0] === '"')
          return a.slice(0, -1) + b.slice(1);
        return;
      }
      if (typeof b == "string" && b[0] === '"' && !(a instanceof Name))
        return `"${a}${b.slice(1)}`;
      return;
    }
    function strConcat(c1, c2) {
      return c2.emptyStr() ? c1 : c1.emptyStr() ? c2 : str`${c1}${c2}`;
    }
    exports.strConcat = strConcat;
    function interpolate(x) {
      return typeof x == "number" || typeof x == "boolean" || x === null ? x : safeStringify(Array.isArray(x) ? x.join(",") : x);
    }
    function stringify(x) {
      return new _Code(safeStringify(x));
    }
    exports.stringify = stringify;
    function safeStringify(x) {
      return JSON.stringify(x).replace(/\u2028/g, "\\u2028").replace(/\u2029/g, "\\u2029");
    }
    exports.safeStringify = safeStringify;
    function getProperty(key) {
      return typeof key == "string" && exports.IDENTIFIER.test(key) ? new _Code(`.${key}`) : _`[${key}]`;
    }
    exports.getProperty = getProperty;
    function getEsmExportName(key) {
      if (typeof key == "string" && exports.IDENTIFIER.test(key)) {
        return new _Code(`${key}`);
      }
      throw new Error(`CodeGen: invalid export name: ${key}, use explicit $id name mapping`);
    }
    exports.getEsmExportName = getEsmExportName;
    function regexpCode(rx) {
      return new _Code(rx.toString());
    }
    exports.regexpCode = regexpCode;
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/compile/codegen/scope.js
var require_scope = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/compile/codegen/scope.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    exports.ValueScope = exports.ValueScopeName = exports.Scope = exports.varKinds = exports.UsedValueState = void 0;
    var code_1 = require_code();
    var ValueError = class extends Error {
      constructor(name) {
        super(`CodeGen: "code" for ${name} not defined`);
        this.value = name.value;
      }
    };
    var UsedValueState;
    (function(UsedValueState2) {
      UsedValueState2[UsedValueState2["Started"] = 0] = "Started";
      UsedValueState2[UsedValueState2["Completed"] = 1] = "Completed";
    })(UsedValueState || (exports.UsedValueState = UsedValueState = {}));
    exports.varKinds = {
      const: new code_1.Name("const"),
      let: new code_1.Name("let"),
      var: new code_1.Name("var")
    };
    var Scope = class {
      constructor({ prefixes, parent } = {}) {
        this._names = {};
        this._prefixes = prefixes;
        this._parent = parent;
      }
      toName(nameOrPrefix) {
        return nameOrPrefix instanceof code_1.Name ? nameOrPrefix : this.name(nameOrPrefix);
      }
      name(prefix) {
        return new code_1.Name(this._newName(prefix));
      }
      _newName(prefix) {
        const ng = this._names[prefix] || this._nameGroup(prefix);
        return `${prefix}${ng.index++}`;
      }
      _nameGroup(prefix) {
        var _a, _b;
        if (((_b = (_a = this._parent) === null || _a === void 0 ? void 0 : _a._prefixes) === null || _b === void 0 ? void 0 : _b.has(prefix)) || this._prefixes && !this._prefixes.has(prefix)) {
          throw new Error(`CodeGen: prefix "${prefix}" is not allowed in this scope`);
        }
        return this._names[prefix] = { prefix, index: 0 };
      }
    };
    exports.Scope = Scope;
    var ValueScopeName = class extends code_1.Name {
      constructor(prefix, nameStr) {
        super(nameStr);
        this.prefix = prefix;
      }
      setValue(value, { property, itemIndex }) {
        this.value = value;
        this.scopePath = (0, code_1._)`.${new code_1.Name(property)}[${itemIndex}]`;
      }
    };
    exports.ValueScopeName = ValueScopeName;
    var line = (0, code_1._)`\n`;
    var ValueScope = class extends Scope {
      constructor(opts) {
        super(opts);
        this._values = {};
        this._scope = opts.scope;
        this.opts = { ...opts, _n: opts.lines ? line : code_1.nil };
      }
      get() {
        return this._scope;
      }
      name(prefix) {
        return new ValueScopeName(prefix, this._newName(prefix));
      }
      value(nameOrPrefix, value) {
        var _a;
        if (value.ref === void 0)
          throw new Error("CodeGen: ref must be passed in value");
        const name = this.toName(nameOrPrefix);
        const { prefix } = name;
        const valueKey = (_a = value.key) !== null && _a !== void 0 ? _a : value.ref;
        let vs = this._values[prefix];
        if (vs) {
          const _name = vs.get(valueKey);
          if (_name)
            return _name;
        } else {
          vs = this._values[prefix] = /* @__PURE__ */ new Map();
        }
        vs.set(valueKey, name);
        const s = this._scope[prefix] || (this._scope[prefix] = []);
        const itemIndex = s.length;
        s[itemIndex] = value.ref;
        name.setValue(value, { property: prefix, itemIndex });
        return name;
      }
      getValue(prefix, keyOrRef) {
        const vs = this._values[prefix];
        if (!vs)
          return;
        return vs.get(keyOrRef);
      }
      scopeRefs(scopeName, values = this._values) {
        return this._reduceValues(values, (name) => {
          if (name.scopePath === void 0)
            throw new Error(`CodeGen: name "${name}" has no value`);
          return (0, code_1._)`${scopeName}${name.scopePath}`;
        });
      }
      scopeCode(values = this._values, usedValues, getCode) {
        return this._reduceValues(values, (name) => {
          if (name.value === void 0)
            throw new Error(`CodeGen: name "${name}" has no value`);
          return name.value.code;
        }, usedValues, getCode);
      }
      _reduceValues(values, valueCode, usedValues = {}, getCode) {
        let code = code_1.nil;
        for (const prefix in values) {
          const vs = values[prefix];
          if (!vs)
            continue;
          const nameSet = usedValues[prefix] = usedValues[prefix] || /* @__PURE__ */ new Map();
          vs.forEach((name) => {
            if (nameSet.has(name))
              return;
            nameSet.set(name, UsedValueState.Started);
            let c = valueCode(name);
            if (c) {
              const def = this.opts.es5 ? exports.varKinds.var : exports.varKinds.const;
              code = (0, code_1._)`${code}${def} ${name} = ${c};${this.opts._n}`;
            } else if (c = getCode === null || getCode === void 0 ? void 0 : getCode(name)) {
              code = (0, code_1._)`${code}${c}${this.opts._n}`;
            } else {
              throw new ValueError(name);
            }
            nameSet.set(name, UsedValueState.Completed);
          });
        }
        return code;
      }
    };
    exports.ValueScope = ValueScope;
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/compile/codegen/index.js
var require_codegen = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/compile/codegen/index.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    exports.or = exports.and = exports.not = exports.CodeGen = exports.operators = exports.varKinds = exports.ValueScopeName = exports.ValueScope = exports.Scope = exports.Name = exports.regexpCode = exports.stringify = exports.getProperty = exports.nil = exports.strConcat = exports.str = exports._ = void 0;
    var code_1 = require_code();
    var scope_1 = require_scope();
    var code_2 = require_code();
    Object.defineProperty(exports, "_", { enumerable: true, get: function() {
      return code_2._;
    } });
    Object.defineProperty(exports, "str", { enumerable: true, get: function() {
      return code_2.str;
    } });
    Object.defineProperty(exports, "strConcat", { enumerable: true, get: function() {
      return code_2.strConcat;
    } });
    Object.defineProperty(exports, "nil", { enumerable: true, get: function() {
      return code_2.nil;
    } });
    Object.defineProperty(exports, "getProperty", { enumerable: true, get: function() {
      return code_2.getProperty;
    } });
    Object.defineProperty(exports, "stringify", { enumerable: true, get: function() {
      return code_2.stringify;
    } });
    Object.defineProperty(exports, "regexpCode", { enumerable: true, get: function() {
      return code_2.regexpCode;
    } });
    Object.defineProperty(exports, "Name", { enumerable: true, get: function() {
      return code_2.Name;
    } });
    var scope_2 = require_scope();
    Object.defineProperty(exports, "Scope", { enumerable: true, get: function() {
      return scope_2.Scope;
    } });
    Object.defineProperty(exports, "ValueScope", { enumerable: true, get: function() {
      return scope_2.ValueScope;
    } });
    Object.defineProperty(exports, "ValueScopeName", { enumerable: true, get: function() {
      return scope_2.ValueScopeName;
    } });
    Object.defineProperty(exports, "varKinds", { enumerable: true, get: function() {
      return scope_2.varKinds;
    } });
    exports.operators = {
      GT: new code_1._Code(">"),
      GTE: new code_1._Code(">="),
      LT: new code_1._Code("<"),
      LTE: new code_1._Code("<="),
      EQ: new code_1._Code("==="),
      NEQ: new code_1._Code("!=="),
      NOT: new code_1._Code("!"),
      OR: new code_1._Code("||"),
      AND: new code_1._Code("&&"),
      ADD: new code_1._Code("+")
    };
    var Node5 = class {
      optimizeNodes() {
        return this;
      }
      optimizeNames(_names, _constants) {
        return this;
      }
    };
    var Def = class extends Node5 {
      constructor(varKind, name, rhs) {
        super();
        this.varKind = varKind;
        this.name = name;
        this.rhs = rhs;
      }
      render({ es5, _n }) {
        const varKind = es5 ? scope_1.varKinds.var : this.varKind;
        const rhs = this.rhs === void 0 ? "" : ` = ${this.rhs}`;
        return `${varKind} ${this.name}${rhs};` + _n;
      }
      optimizeNames(names, constants3) {
        if (!names[this.name.str])
          return;
        if (this.rhs)
          this.rhs = optimizeExpr(this.rhs, names, constants3);
        return this;
      }
      get names() {
        return this.rhs instanceof code_1._CodeOrName ? this.rhs.names : {};
      }
    };
    var Assign = class extends Node5 {
      constructor(lhs, rhs, sideEffects) {
        super();
        this.lhs = lhs;
        this.rhs = rhs;
        this.sideEffects = sideEffects;
      }
      render({ _n }) {
        return `${this.lhs} = ${this.rhs};` + _n;
      }
      optimizeNames(names, constants3) {
        if (this.lhs instanceof code_1.Name && !names[this.lhs.str] && !this.sideEffects)
          return;
        this.rhs = optimizeExpr(this.rhs, names, constants3);
        return this;
      }
      get names() {
        const names = this.lhs instanceof code_1.Name ? {} : { ...this.lhs.names };
        return addExprNames(names, this.rhs);
      }
    };
    var AssignOp = class extends Assign {
      constructor(lhs, op, rhs, sideEffects) {
        super(lhs, rhs, sideEffects);
        this.op = op;
      }
      render({ _n }) {
        return `${this.lhs} ${this.op}= ${this.rhs};` + _n;
      }
    };
    var Label = class extends Node5 {
      constructor(label) {
        super();
        this.label = label;
        this.names = {};
      }
      render({ _n }) {
        return `${this.label}:` + _n;
      }
    };
    var Break = class extends Node5 {
      constructor(label) {
        super();
        this.label = label;
        this.names = {};
      }
      render({ _n }) {
        const label = this.label ? ` ${this.label}` : "";
        return `break${label};` + _n;
      }
    };
    var Throw = class extends Node5 {
      constructor(error) {
        super();
        this.error = error;
      }
      render({ _n }) {
        return `throw ${this.error};` + _n;
      }
      get names() {
        return this.error.names;
      }
    };
    var AnyCode = class extends Node5 {
      constructor(code) {
        super();
        this.code = code;
      }
      render({ _n }) {
        return `${this.code};` + _n;
      }
      optimizeNodes() {
        return `${this.code}` ? this : void 0;
      }
      optimizeNames(names, constants3) {
        this.code = optimizeExpr(this.code, names, constants3);
        return this;
      }
      get names() {
        return this.code instanceof code_1._CodeOrName ? this.code.names : {};
      }
    };
    var ParentNode = class extends Node5 {
      constructor(nodes = []) {
        super();
        this.nodes = nodes;
      }
      render(opts) {
        return this.nodes.reduce((code, n) => code + n.render(opts), "");
      }
      optimizeNodes() {
        const { nodes } = this;
        let i = nodes.length;
        while (i--) {
          const n = nodes[i].optimizeNodes();
          if (Array.isArray(n))
            nodes.splice(i, 1, ...n);
          else if (n)
            nodes[i] = n;
          else
            nodes.splice(i, 1);
        }
        return nodes.length > 0 ? this : void 0;
      }
      optimizeNames(names, constants3) {
        const { nodes } = this;
        let i = nodes.length;
        while (i--) {
          const n = nodes[i];
          if (n.optimizeNames(names, constants3))
            continue;
          subtractNames(names, n.names);
          nodes.splice(i, 1);
        }
        return nodes.length > 0 ? this : void 0;
      }
      get names() {
        return this.nodes.reduce((names, n) => addNames(names, n.names), {});
      }
    };
    var BlockNode = class extends ParentNode {
      render(opts) {
        return "{" + opts._n + super.render(opts) + "}" + opts._n;
      }
    };
    var Root = class extends ParentNode {
    };
    var Else = class extends BlockNode {
    };
    Else.kind = "else";
    var If = class _If extends BlockNode {
      constructor(condition, nodes) {
        super(nodes);
        this.condition = condition;
      }
      render(opts) {
        let code = `if(${this.condition})` + super.render(opts);
        if (this.else)
          code += "else " + this.else.render(opts);
        return code;
      }
      optimizeNodes() {
        super.optimizeNodes();
        const cond = this.condition;
        if (cond === true)
          return this.nodes;
        let e = this.else;
        if (e) {
          const ns = e.optimizeNodes();
          e = this.else = Array.isArray(ns) ? new Else(ns) : ns;
        }
        if (e) {
          if (cond === false)
            return e instanceof _If ? e : e.nodes;
          if (this.nodes.length)
            return this;
          return new _If(not(cond), e instanceof _If ? [e] : e.nodes);
        }
        if (cond === false || !this.nodes.length)
          return void 0;
        return this;
      }
      optimizeNames(names, constants3) {
        var _a;
        this.else = (_a = this.else) === null || _a === void 0 ? void 0 : _a.optimizeNames(names, constants3);
        if (!(super.optimizeNames(names, constants3) || this.else))
          return;
        this.condition = optimizeExpr(this.condition, names, constants3);
        return this;
      }
      get names() {
        const names = super.names;
        addExprNames(names, this.condition);
        if (this.else)
          addNames(names, this.else.names);
        return names;
      }
    };
    If.kind = "if";
    var For = class extends BlockNode {
    };
    For.kind = "for";
    var ForLoop = class extends For {
      constructor(iteration) {
        super();
        this.iteration = iteration;
      }
      render(opts) {
        return `for(${this.iteration})` + super.render(opts);
      }
      optimizeNames(names, constants3) {
        if (!super.optimizeNames(names, constants3))
          return;
        this.iteration = optimizeExpr(this.iteration, names, constants3);
        return this;
      }
      get names() {
        return addNames(super.names, this.iteration.names);
      }
    };
    var ForRange = class extends For {
      constructor(varKind, name, from, to) {
        super();
        this.varKind = varKind;
        this.name = name;
        this.from = from;
        this.to = to;
      }
      render(opts) {
        const varKind = opts.es5 ? scope_1.varKinds.var : this.varKind;
        const { name, from, to } = this;
        return `for(${varKind} ${name}=${from}; ${name}<${to}; ${name}++)` + super.render(opts);
      }
      get names() {
        const names = addExprNames(super.names, this.from);
        return addExprNames(names, this.to);
      }
    };
    var ForIter = class extends For {
      constructor(loop, varKind, name, iterable) {
        super();
        this.loop = loop;
        this.varKind = varKind;
        this.name = name;
        this.iterable = iterable;
      }
      render(opts) {
        return `for(${this.varKind} ${this.name} ${this.loop} ${this.iterable})` + super.render(opts);
      }
      optimizeNames(names, constants3) {
        if (!super.optimizeNames(names, constants3))
          return;
        this.iterable = optimizeExpr(this.iterable, names, constants3);
        return this;
      }
      get names() {
        return addNames(super.names, this.iterable.names);
      }
    };
    var Func = class extends BlockNode {
      constructor(name, args, async) {
        super();
        this.name = name;
        this.args = args;
        this.async = async;
      }
      render(opts) {
        const _async = this.async ? "async " : "";
        return `${_async}function ${this.name}(${this.args})` + super.render(opts);
      }
    };
    Func.kind = "func";
    var Return = class extends ParentNode {
      render(opts) {
        return "return " + super.render(opts);
      }
    };
    Return.kind = "return";
    var Try = class extends BlockNode {
      render(opts) {
        let code = "try" + super.render(opts);
        if (this.catch)
          code += this.catch.render(opts);
        if (this.finally)
          code += this.finally.render(opts);
        return code;
      }
      optimizeNodes() {
        var _a, _b;
        super.optimizeNodes();
        (_a = this.catch) === null || _a === void 0 ? void 0 : _a.optimizeNodes();
        (_b = this.finally) === null || _b === void 0 ? void 0 : _b.optimizeNodes();
        return this;
      }
      optimizeNames(names, constants3) {
        var _a, _b;
        super.optimizeNames(names, constants3);
        (_a = this.catch) === null || _a === void 0 ? void 0 : _a.optimizeNames(names, constants3);
        (_b = this.finally) === null || _b === void 0 ? void 0 : _b.optimizeNames(names, constants3);
        return this;
      }
      get names() {
        const names = super.names;
        if (this.catch)
          addNames(names, this.catch.names);
        if (this.finally)
          addNames(names, this.finally.names);
        return names;
      }
    };
    var Catch = class extends BlockNode {
      constructor(error) {
        super();
        this.error = error;
      }
      render(opts) {
        return `catch(${this.error})` + super.render(opts);
      }
    };
    Catch.kind = "catch";
    var Finally = class extends BlockNode {
      render(opts) {
        return "finally" + super.render(opts);
      }
    };
    Finally.kind = "finally";
    var CodeGen = class {
      constructor(extScope, opts = {}) {
        this._values = {};
        this._blockStarts = [];
        this._constants = {};
        this.opts = { ...opts, _n: opts.lines ? "\n" : "" };
        this._extScope = extScope;
        this._scope = new scope_1.Scope({ parent: extScope });
        this._nodes = [new Root()];
      }
      toString() {
        return this._root.render(this.opts);
      }
      // returns unique name in the internal scope
      name(prefix) {
        return this._scope.name(prefix);
      }
      // reserves unique name in the external scope
      scopeName(prefix) {
        return this._extScope.name(prefix);
      }
      // reserves unique name in the external scope and assigns value to it
      scopeValue(prefixOrName, value) {
        const name = this._extScope.value(prefixOrName, value);
        const vs = this._values[name.prefix] || (this._values[name.prefix] = /* @__PURE__ */ new Set());
        vs.add(name);
        return name;
      }
      getScopeValue(prefix, keyOrRef) {
        return this._extScope.getValue(prefix, keyOrRef);
      }
      // return code that assigns values in the external scope to the names that are used internally
      // (same names that were returned by gen.scopeName or gen.scopeValue)
      scopeRefs(scopeName) {
        return this._extScope.scopeRefs(scopeName, this._values);
      }
      scopeCode() {
        return this._extScope.scopeCode(this._values);
      }
      _def(varKind, nameOrPrefix, rhs, constant) {
        const name = this._scope.toName(nameOrPrefix);
        if (rhs !== void 0 && constant)
          this._constants[name.str] = rhs;
        this._leafNode(new Def(varKind, name, rhs));
        return name;
      }
      // `const` declaration (`var` in es5 mode)
      const(nameOrPrefix, rhs, _constant) {
        return this._def(scope_1.varKinds.const, nameOrPrefix, rhs, _constant);
      }
      // `let` declaration with optional assignment (`var` in es5 mode)
      let(nameOrPrefix, rhs, _constant) {
        return this._def(scope_1.varKinds.let, nameOrPrefix, rhs, _constant);
      }
      // `var` declaration with optional assignment
      var(nameOrPrefix, rhs, _constant) {
        return this._def(scope_1.varKinds.var, nameOrPrefix, rhs, _constant);
      }
      // assignment code
      assign(lhs, rhs, sideEffects) {
        return this._leafNode(new Assign(lhs, rhs, sideEffects));
      }
      // `+=` code
      add(lhs, rhs) {
        return this._leafNode(new AssignOp(lhs, exports.operators.ADD, rhs));
      }
      // appends passed SafeExpr to code or executes Block
      code(c) {
        if (typeof c == "function")
          c();
        else if (c !== code_1.nil)
          this._leafNode(new AnyCode(c));
        return this;
      }
      // returns code for object literal for the passed argument list of key-value pairs
      object(...keyValues) {
        const code = ["{"];
        for (const [key, value] of keyValues) {
          if (code.length > 1)
            code.push(",");
          code.push(key);
          if (key !== value || this.opts.es5) {
            code.push(":");
            (0, code_1.addCodeArg)(code, value);
          }
        }
        code.push("}");
        return new code_1._Code(code);
      }
      // `if` clause (or statement if `thenBody` and, optionally, `elseBody` are passed)
      if(condition, thenBody, elseBody) {
        this._blockNode(new If(condition));
        if (thenBody && elseBody) {
          this.code(thenBody).else().code(elseBody).endIf();
        } else if (thenBody) {
          this.code(thenBody).endIf();
        } else if (elseBody) {
          throw new Error('CodeGen: "else" body without "then" body');
        }
        return this;
      }
      // `else if` clause - invalid without `if` or after `else` clauses
      elseIf(condition) {
        return this._elseNode(new If(condition));
      }
      // `else` clause - only valid after `if` or `else if` clauses
      else() {
        return this._elseNode(new Else());
      }
      // end `if` statement (needed if gen.if was used only with condition)
      endIf() {
        return this._endBlockNode(If, Else);
      }
      _for(node, forBody) {
        this._blockNode(node);
        if (forBody)
          this.code(forBody).endFor();
        return this;
      }
      // a generic `for` clause (or statement if `forBody` is passed)
      for(iteration, forBody) {
        return this._for(new ForLoop(iteration), forBody);
      }
      // `for` statement for a range of values
      forRange(nameOrPrefix, from, to, forBody, varKind = this.opts.es5 ? scope_1.varKinds.var : scope_1.varKinds.let) {
        const name = this._scope.toName(nameOrPrefix);
        return this._for(new ForRange(varKind, name, from, to), () => forBody(name));
      }
      // `for-of` statement (in es5 mode replace with a normal for loop)
      forOf(nameOrPrefix, iterable, forBody, varKind = scope_1.varKinds.const) {
        const name = this._scope.toName(nameOrPrefix);
        if (this.opts.es5) {
          const arr = iterable instanceof code_1.Name ? iterable : this.var("_arr", iterable);
          return this.forRange("_i", 0, (0, code_1._)`${arr}.length`, (i) => {
            this.var(name, (0, code_1._)`${arr}[${i}]`);
            forBody(name);
          });
        }
        return this._for(new ForIter("of", varKind, name, iterable), () => forBody(name));
      }
      // `for-in` statement.
      // With option `ownProperties` replaced with a `for-of` loop for object keys
      forIn(nameOrPrefix, obj, forBody, varKind = this.opts.es5 ? scope_1.varKinds.var : scope_1.varKinds.const) {
        if (this.opts.ownProperties) {
          return this.forOf(nameOrPrefix, (0, code_1._)`Object.keys(${obj})`, forBody);
        }
        const name = this._scope.toName(nameOrPrefix);
        return this._for(new ForIter("in", varKind, name, obj), () => forBody(name));
      }
      // end `for` loop
      endFor() {
        return this._endBlockNode(For);
      }
      // `label` statement
      label(label) {
        return this._leafNode(new Label(label));
      }
      // `break` statement
      break(label) {
        return this._leafNode(new Break(label));
      }
      // `return` statement
      return(value) {
        const node = new Return();
        this._blockNode(node);
        this.code(value);
        if (node.nodes.length !== 1)
          throw new Error('CodeGen: "return" should have one node');
        return this._endBlockNode(Return);
      }
      // `try` statement
      try(tryBody, catchCode, finallyCode) {
        if (!catchCode && !finallyCode)
          throw new Error('CodeGen: "try" without "catch" and "finally"');
        const node = new Try();
        this._blockNode(node);
        this.code(tryBody);
        if (catchCode) {
          const error = this.name("e");
          this._currNode = node.catch = new Catch(error);
          catchCode(error);
        }
        if (finallyCode) {
          this._currNode = node.finally = new Finally();
          this.code(finallyCode);
        }
        return this._endBlockNode(Catch, Finally);
      }
      // `throw` statement
      throw(error) {
        return this._leafNode(new Throw(error));
      }
      // start self-balancing block
      block(body, nodeCount) {
        this._blockStarts.push(this._nodes.length);
        if (body)
          this.code(body).endBlock(nodeCount);
        return this;
      }
      // end the current self-balancing block
      endBlock(nodeCount) {
        const len = this._blockStarts.pop();
        if (len === void 0)
          throw new Error("CodeGen: not in self-balancing block");
        const toClose = this._nodes.length - len;
        if (toClose < 0 || nodeCount !== void 0 && toClose !== nodeCount) {
          throw new Error(`CodeGen: wrong number of nodes: ${toClose} vs ${nodeCount} expected`);
        }
        this._nodes.length = len;
        return this;
      }
      // `function` heading (or definition if funcBody is passed)
      func(name, args = code_1.nil, async, funcBody) {
        this._blockNode(new Func(name, args, async));
        if (funcBody)
          this.code(funcBody).endFunc();
        return this;
      }
      // end function definition
      endFunc() {
        return this._endBlockNode(Func);
      }
      optimize(n = 1) {
        while (n-- > 0) {
          this._root.optimizeNodes();
          this._root.optimizeNames(this._root.names, this._constants);
        }
      }
      _leafNode(node) {
        this._currNode.nodes.push(node);
        return this;
      }
      _blockNode(node) {
        this._currNode.nodes.push(node);
        this._nodes.push(node);
      }
      _endBlockNode(N1, N2) {
        const n = this._currNode;
        if (n instanceof N1 || N2 && n instanceof N2) {
          this._nodes.pop();
          return this;
        }
        throw new Error(`CodeGen: not in block "${N2 ? `${N1.kind}/${N2.kind}` : N1.kind}"`);
      }
      _elseNode(node) {
        const n = this._currNode;
        if (!(n instanceof If)) {
          throw new Error('CodeGen: "else" without "if"');
        }
        this._currNode = n.else = node;
        return this;
      }
      get _root() {
        return this._nodes[0];
      }
      get _currNode() {
        const ns = this._nodes;
        return ns[ns.length - 1];
      }
      set _currNode(node) {
        const ns = this._nodes;
        ns[ns.length - 1] = node;
      }
    };
    exports.CodeGen = CodeGen;
    function addNames(names, from) {
      for (const n in from)
        names[n] = (names[n] || 0) + (from[n] || 0);
      return names;
    }
    function addExprNames(names, from) {
      return from instanceof code_1._CodeOrName ? addNames(names, from.names) : names;
    }
    function optimizeExpr(expr, names, constants3) {
      if (expr instanceof code_1.Name)
        return replaceName(expr);
      if (!canOptimize(expr))
        return expr;
      return new code_1._Code(expr._items.reduce((items, c) => {
        if (c instanceof code_1.Name)
          c = replaceName(c);
        if (c instanceof code_1._Code)
          items.push(...c._items);
        else
          items.push(c);
        return items;
      }, []));
      function replaceName(n) {
        const c = constants3[n.str];
        if (c === void 0 || names[n.str] !== 1)
          return n;
        delete names[n.str];
        return c;
      }
      function canOptimize(e) {
        return e instanceof code_1._Code && e._items.some((c) => c instanceof code_1.Name && names[c.str] === 1 && constants3[c.str] !== void 0);
      }
    }
    function subtractNames(names, from) {
      for (const n in from)
        names[n] = (names[n] || 0) - (from[n] || 0);
    }
    function not(x) {
      return typeof x == "boolean" || typeof x == "number" || x === null ? !x : (0, code_1._)`!${par(x)}`;
    }
    exports.not = not;
    var andCode = mappend(exports.operators.AND);
    function and(...args) {
      return args.reduce(andCode);
    }
    exports.and = and;
    var orCode = mappend(exports.operators.OR);
    function or(...args) {
      return args.reduce(orCode);
    }
    exports.or = or;
    function mappend(op) {
      return (x, y) => x === code_1.nil ? y : y === code_1.nil ? x : (0, code_1._)`${par(x)} ${op} ${par(y)}`;
    }
    function par(x) {
      return x instanceof code_1.Name ? x : (0, code_1._)`(${x})`;
    }
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/compile/util.js
var require_util = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/compile/util.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    exports.checkStrictMode = exports.getErrorPath = exports.Type = exports.useFunc = exports.setEvaluated = exports.evaluatedPropsToName = exports.mergeEvaluated = exports.eachItem = exports.unescapeJsonPointer = exports.escapeJsonPointer = exports.escapeFragment = exports.unescapeFragment = exports.schemaRefOrVal = exports.schemaHasRulesButRef = exports.schemaHasRules = exports.checkUnknownRules = exports.alwaysValidSchema = exports.toHash = void 0;
    var codegen_1 = require_codegen();
    var code_1 = require_code();
    function toHash(arr) {
      const hash = {};
      for (const item of arr)
        hash[item] = true;
      return hash;
    }
    exports.toHash = toHash;
    function alwaysValidSchema(it, schema) {
      if (typeof schema == "boolean")
        return schema;
      if (Object.keys(schema).length === 0)
        return true;
      checkUnknownRules(it, schema);
      return !schemaHasRules(schema, it.self.RULES.all);
    }
    exports.alwaysValidSchema = alwaysValidSchema;
    function checkUnknownRules(it, schema = it.schema) {
      const { opts, self } = it;
      if (!opts.strictSchema)
        return;
      if (typeof schema === "boolean")
        return;
      const rules = self.RULES.keywords;
      for (const key in schema) {
        if (!rules[key])
          checkStrictMode(it, `unknown keyword: "${key}"`);
      }
    }
    exports.checkUnknownRules = checkUnknownRules;
    function schemaHasRules(schema, rules) {
      if (typeof schema == "boolean")
        return !schema;
      for (const key in schema)
        if (rules[key])
          return true;
      return false;
    }
    exports.schemaHasRules = schemaHasRules;
    function schemaHasRulesButRef(schema, RULES) {
      if (typeof schema == "boolean")
        return !schema;
      for (const key in schema)
        if (key !== "$ref" && RULES.all[key])
          return true;
      return false;
    }
    exports.schemaHasRulesButRef = schemaHasRulesButRef;
    function schemaRefOrVal({ topSchemaRef, schemaPath }, schema, keyword, $data) {
      if (!$data) {
        if (typeof schema == "number" || typeof schema == "boolean")
          return schema;
        if (typeof schema == "string")
          return (0, codegen_1._)`${schema}`;
      }
      return (0, codegen_1._)`${topSchemaRef}${schemaPath}${(0, codegen_1.getProperty)(keyword)}`;
    }
    exports.schemaRefOrVal = schemaRefOrVal;
    function unescapeFragment(str) {
      return unescapeJsonPointer(decodeURIComponent(str));
    }
    exports.unescapeFragment = unescapeFragment;
    function escapeFragment(str) {
      return encodeURIComponent(escapeJsonPointer(str));
    }
    exports.escapeFragment = escapeFragment;
    function escapeJsonPointer(str) {
      if (typeof str == "number")
        return `${str}`;
      return str.replace(/~/g, "~0").replace(/\//g, "~1");
    }
    exports.escapeJsonPointer = escapeJsonPointer;
    function unescapeJsonPointer(str) {
      return str.replace(/~1/g, "/").replace(/~0/g, "~");
    }
    exports.unescapeJsonPointer = unescapeJsonPointer;
    function eachItem(xs, f) {
      if (Array.isArray(xs)) {
        for (const x of xs)
          f(x);
      } else {
        f(xs);
      }
    }
    exports.eachItem = eachItem;
    function makeMergeEvaluated({ mergeNames, mergeToName, mergeValues, resultToName }) {
      return (gen, from, to, toName) => {
        const res = to === void 0 ? from : to instanceof codegen_1.Name ? (from instanceof codegen_1.Name ? mergeNames(gen, from, to) : mergeToName(gen, from, to), to) : from instanceof codegen_1.Name ? (mergeToName(gen, to, from), from) : mergeValues(from, to);
        return toName === codegen_1.Name && !(res instanceof codegen_1.Name) ? resultToName(gen, res) : res;
      };
    }
    exports.mergeEvaluated = {
      props: makeMergeEvaluated({
        mergeNames: (gen, from, to) => gen.if((0, codegen_1._)`${to} !== true && ${from} !== undefined`, () => {
          gen.if((0, codegen_1._)`${from} === true`, () => gen.assign(to, true), () => gen.assign(to, (0, codegen_1._)`${to} || {}`).code((0, codegen_1._)`Object.assign(${to}, ${from})`));
        }),
        mergeToName: (gen, from, to) => gen.if((0, codegen_1._)`${to} !== true`, () => {
          if (from === true) {
            gen.assign(to, true);
          } else {
            gen.assign(to, (0, codegen_1._)`${to} || {}`);
            setEvaluated(gen, to, from);
          }
        }),
        mergeValues: (from, to) => from === true ? true : { ...from, ...to },
        resultToName: evaluatedPropsToName
      }),
      items: makeMergeEvaluated({
        mergeNames: (gen, from, to) => gen.if((0, codegen_1._)`${to} !== true && ${from} !== undefined`, () => gen.assign(to, (0, codegen_1._)`${from} === true ? true : ${to} > ${from} ? ${to} : ${from}`)),
        mergeToName: (gen, from, to) => gen.if((0, codegen_1._)`${to} !== true`, () => gen.assign(to, from === true ? true : (0, codegen_1._)`${to} > ${from} ? ${to} : ${from}`)),
        mergeValues: (from, to) => from === true ? true : Math.max(from, to),
        resultToName: (gen, items) => gen.var("items", items)
      })
    };
    function evaluatedPropsToName(gen, ps) {
      if (ps === true)
        return gen.var("props", true);
      const props = gen.var("props", (0, codegen_1._)`{}`);
      if (ps !== void 0)
        setEvaluated(gen, props, ps);
      return props;
    }
    exports.evaluatedPropsToName = evaluatedPropsToName;
    function setEvaluated(gen, props, ps) {
      Object.keys(ps).forEach((p) => gen.assign((0, codegen_1._)`${props}${(0, codegen_1.getProperty)(p)}`, true));
    }
    exports.setEvaluated = setEvaluated;
    var snippets = {};
    function useFunc(gen, f) {
      return gen.scopeValue("func", {
        ref: f,
        code: snippets[f.code] || (snippets[f.code] = new code_1._Code(f.code))
      });
    }
    exports.useFunc = useFunc;
    var Type;
    (function(Type2) {
      Type2[Type2["Num"] = 0] = "Num";
      Type2[Type2["Str"] = 1] = "Str";
    })(Type || (exports.Type = Type = {}));
    function getErrorPath(dataProp, dataPropType, jsPropertySyntax) {
      if (dataProp instanceof codegen_1.Name) {
        const isNumber = dataPropType === Type.Num;
        return jsPropertySyntax ? isNumber ? (0, codegen_1._)`"[" + ${dataProp} + "]"` : (0, codegen_1._)`"['" + ${dataProp} + "']"` : isNumber ? (0, codegen_1._)`"/" + ${dataProp}` : (0, codegen_1._)`"/" + ${dataProp}.replace(/~/g, "~0").replace(/\\//g, "~1")`;
      }
      return jsPropertySyntax ? (0, codegen_1.getProperty)(dataProp).toString() : "/" + escapeJsonPointer(dataProp);
    }
    exports.getErrorPath = getErrorPath;
    function checkStrictMode(it, msg, mode = it.opts.strictSchema) {
      if (!mode)
        return;
      msg = `strict mode: ${msg}`;
      if (mode === true)
        throw new Error(msg);
      it.self.logger.warn(msg);
    }
    exports.checkStrictMode = checkStrictMode;
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/compile/names.js
var require_names = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/compile/names.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    var codegen_1 = require_codegen();
    var names = {
      // validation function arguments
      data: new codegen_1.Name("data"),
      // data passed to validation function
      // args passed from referencing schema
      valCxt: new codegen_1.Name("valCxt"),
      // validation/data context - should not be used directly, it is destructured to the names below
      instancePath: new codegen_1.Name("instancePath"),
      parentData: new codegen_1.Name("parentData"),
      parentDataProperty: new codegen_1.Name("parentDataProperty"),
      rootData: new codegen_1.Name("rootData"),
      // root data - same as the data passed to the first/top validation function
      dynamicAnchors: new codegen_1.Name("dynamicAnchors"),
      // used to support recursiveRef and dynamicRef
      // function scoped variables
      vErrors: new codegen_1.Name("vErrors"),
      // null or array of validation errors
      errors: new codegen_1.Name("errors"),
      // counter of validation errors
      this: new codegen_1.Name("this"),
      // "globals"
      self: new codegen_1.Name("self"),
      scope: new codegen_1.Name("scope"),
      // JTD serialize/parse name for JSON string and position
      json: new codegen_1.Name("json"),
      jsonPos: new codegen_1.Name("jsonPos"),
      jsonLen: new codegen_1.Name("jsonLen"),
      jsonPart: new codegen_1.Name("jsonPart")
    };
    exports.default = names;
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/compile/errors.js
var require_errors = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/compile/errors.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    exports.extendErrors = exports.resetErrorsCount = exports.reportExtraError = exports.reportError = exports.keyword$DataError = exports.keywordError = void 0;
    var codegen_1 = require_codegen();
    var util_1 = require_util();
    var names_1 = require_names();
    exports.keywordError = {
      message: ({ keyword }) => (0, codegen_1.str)`must pass "${keyword}" keyword validation`
    };
    exports.keyword$DataError = {
      message: ({ keyword, schemaType }) => schemaType ? (0, codegen_1.str)`"${keyword}" keyword must be ${schemaType} ($data)` : (0, codegen_1.str)`"${keyword}" keyword is invalid ($data)`
    };
    function reportError(cxt, error = exports.keywordError, errorPaths, overrideAllErrors) {
      const { it } = cxt;
      const { gen, compositeRule, allErrors } = it;
      const errObj = errorObjectCode(cxt, error, errorPaths);
      if (overrideAllErrors !== null && overrideAllErrors !== void 0 ? overrideAllErrors : compositeRule || allErrors) {
        addError(gen, errObj);
      } else {
        returnErrors(it, (0, codegen_1._)`[${errObj}]`);
      }
    }
    exports.reportError = reportError;
    function reportExtraError(cxt, error = exports.keywordError, errorPaths) {
      const { it } = cxt;
      const { gen, compositeRule, allErrors } = it;
      const errObj = errorObjectCode(cxt, error, errorPaths);
      addError(gen, errObj);
      if (!(compositeRule || allErrors)) {
        returnErrors(it, names_1.default.vErrors);
      }
    }
    exports.reportExtraError = reportExtraError;
    function resetErrorsCount(gen, errsCount) {
      gen.assign(names_1.default.errors, errsCount);
      gen.if((0, codegen_1._)`${names_1.default.vErrors} !== null`, () => gen.if(errsCount, () => gen.assign((0, codegen_1._)`${names_1.default.vErrors}.length`, errsCount), () => gen.assign(names_1.default.vErrors, null)));
    }
    exports.resetErrorsCount = resetErrorsCount;
    function extendErrors({ gen, keyword, schemaValue, data, errsCount, it }) {
      if (errsCount === void 0)
        throw new Error("ajv implementation error");
      const err = gen.name("err");
      gen.forRange("i", errsCount, names_1.default.errors, (i) => {
        gen.const(err, (0, codegen_1._)`${names_1.default.vErrors}[${i}]`);
        gen.if((0, codegen_1._)`${err}.instancePath === undefined`, () => gen.assign((0, codegen_1._)`${err}.instancePath`, (0, codegen_1.strConcat)(names_1.default.instancePath, it.errorPath)));
        gen.assign((0, codegen_1._)`${err}.schemaPath`, (0, codegen_1.str)`${it.errSchemaPath}/${keyword}`);
        if (it.opts.verbose) {
          gen.assign((0, codegen_1._)`${err}.schema`, schemaValue);
          gen.assign((0, codegen_1._)`${err}.data`, data);
        }
      });
    }
    exports.extendErrors = extendErrors;
    function addError(gen, errObj) {
      const err = gen.const("err", errObj);
      gen.if((0, codegen_1._)`${names_1.default.vErrors} === null`, () => gen.assign(names_1.default.vErrors, (0, codegen_1._)`[${err}]`), (0, codegen_1._)`${names_1.default.vErrors}.push(${err})`);
      gen.code((0, codegen_1._)`${names_1.default.errors}++`);
    }
    function returnErrors(it, errs) {
      const { gen, validateName, schemaEnv } = it;
      if (schemaEnv.$async) {
        gen.throw((0, codegen_1._)`new ${it.ValidationError}(${errs})`);
      } else {
        gen.assign((0, codegen_1._)`${validateName}.errors`, errs);
        gen.return(false);
      }
    }
    var E = {
      keyword: new codegen_1.Name("keyword"),
      schemaPath: new codegen_1.Name("schemaPath"),
      // also used in JTD errors
      params: new codegen_1.Name("params"),
      propertyName: new codegen_1.Name("propertyName"),
      message: new codegen_1.Name("message"),
      schema: new codegen_1.Name("schema"),
      parentSchema: new codegen_1.Name("parentSchema")
    };
    function errorObjectCode(cxt, error, errorPaths) {
      const { createErrors } = cxt.it;
      if (createErrors === false)
        return (0, codegen_1._)`{}`;
      return errorObject(cxt, error, errorPaths);
    }
    function errorObject(cxt, error, errorPaths = {}) {
      const { gen, it } = cxt;
      const keyValues = [
        errorInstancePath(it, errorPaths),
        errorSchemaPath(cxt, errorPaths)
      ];
      extraErrorProps(cxt, error, keyValues);
      return gen.object(...keyValues);
    }
    function errorInstancePath({ errorPath }, { instancePath }) {
      const instPath = instancePath ? (0, codegen_1.str)`${errorPath}${(0, util_1.getErrorPath)(instancePath, util_1.Type.Str)}` : errorPath;
      return [names_1.default.instancePath, (0, codegen_1.strConcat)(names_1.default.instancePath, instPath)];
    }
    function errorSchemaPath({ keyword, it: { errSchemaPath } }, { schemaPath, parentSchema }) {
      let schPath = parentSchema ? errSchemaPath : (0, codegen_1.str)`${errSchemaPath}/${keyword}`;
      if (schemaPath) {
        schPath = (0, codegen_1.str)`${schPath}${(0, util_1.getErrorPath)(schemaPath, util_1.Type.Str)}`;
      }
      return [E.schemaPath, schPath];
    }
    function extraErrorProps(cxt, { params, message }, keyValues) {
      const { keyword, data, schemaValue, it } = cxt;
      const { opts, propertyName, topSchemaRef, schemaPath } = it;
      keyValues.push([E.keyword, keyword], [E.params, typeof params == "function" ? params(cxt) : params || (0, codegen_1._)`{}`]);
      if (opts.messages) {
        keyValues.push([E.message, typeof message == "function" ? message(cxt) : message]);
      }
      if (opts.verbose) {
        keyValues.push([E.schema, schemaValue], [E.parentSchema, (0, codegen_1._)`${topSchemaRef}${schemaPath}`], [names_1.default.data, data]);
      }
      if (propertyName)
        keyValues.push([E.propertyName, propertyName]);
    }
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/compile/validate/boolSchema.js
var require_boolSchema = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/compile/validate/boolSchema.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    exports.boolOrEmptySchema = exports.topBoolOrEmptySchema = void 0;
    var errors_1 = require_errors();
    var codegen_1 = require_codegen();
    var names_1 = require_names();
    var boolError = {
      message: "boolean schema is false"
    };
    function topBoolOrEmptySchema(it) {
      const { gen, schema, validateName } = it;
      if (schema === false) {
        falseSchemaError(it, false);
      } else if (typeof schema == "object" && schema.$async === true) {
        gen.return(names_1.default.data);
      } else {
        gen.assign((0, codegen_1._)`${validateName}.errors`, null);
        gen.return(true);
      }
    }
    exports.topBoolOrEmptySchema = topBoolOrEmptySchema;
    function boolOrEmptySchema(it, valid) {
      const { gen, schema } = it;
      if (schema === false) {
        gen.var(valid, false);
        falseSchemaError(it);
      } else {
        gen.var(valid, true);
      }
    }
    exports.boolOrEmptySchema = boolOrEmptySchema;
    function falseSchemaError(it, overrideAllErrors) {
      const { gen, data } = it;
      const cxt = {
        gen,
        keyword: "false schema",
        data,
        schema: false,
        schemaCode: false,
        schemaValue: false,
        params: {},
        it
      };
      (0, errors_1.reportError)(cxt, boolError, void 0, overrideAllErrors);
    }
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/compile/rules.js
var require_rules = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/compile/rules.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    exports.getRules = exports.isJSONType = void 0;
    var _jsonTypes = ["string", "number", "integer", "boolean", "null", "object", "array"];
    var jsonTypes = new Set(_jsonTypes);
    function isJSONType(x) {
      return typeof x == "string" && jsonTypes.has(x);
    }
    exports.isJSONType = isJSONType;
    function getRules() {
      const groups = {
        number: { type: "number", rules: [] },
        string: { type: "string", rules: [] },
        array: { type: "array", rules: [] },
        object: { type: "object", rules: [] }
      };
      return {
        types: { ...groups, integer: true, boolean: true, null: true },
        rules: [{ rules: [] }, groups.number, groups.string, groups.array, groups.object],
        post: { rules: [] },
        all: {},
        keywords: {}
      };
    }
    exports.getRules = getRules;
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/compile/validate/applicability.js
var require_applicability = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/compile/validate/applicability.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    exports.shouldUseRule = exports.shouldUseGroup = exports.schemaHasRulesForType = void 0;
    function schemaHasRulesForType({ schema, self }, type) {
      const group = self.RULES.types[type];
      return group && group !== true && shouldUseGroup(schema, group);
    }
    exports.schemaHasRulesForType = schemaHasRulesForType;
    function shouldUseGroup(schema, group) {
      return group.rules.some((rule) => shouldUseRule(schema, rule));
    }
    exports.shouldUseGroup = shouldUseGroup;
    function shouldUseRule(schema, rule) {
      var _a;
      return schema[rule.keyword] !== void 0 || ((_a = rule.definition.implements) === null || _a === void 0 ? void 0 : _a.some((kwd) => schema[kwd] !== void 0));
    }
    exports.shouldUseRule = shouldUseRule;
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/compile/validate/dataType.js
var require_dataType = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/compile/validate/dataType.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    exports.reportTypeError = exports.checkDataTypes = exports.checkDataType = exports.coerceAndCheckDataType = exports.getJSONTypes = exports.getSchemaTypes = exports.DataType = void 0;
    var rules_1 = require_rules();
    var applicability_1 = require_applicability();
    var errors_1 = require_errors();
    var codegen_1 = require_codegen();
    var util_1 = require_util();
    var DataType;
    (function(DataType2) {
      DataType2[DataType2["Correct"] = 0] = "Correct";
      DataType2[DataType2["Wrong"] = 1] = "Wrong";
    })(DataType || (exports.DataType = DataType = {}));
    function getSchemaTypes(schema) {
      const types = getJSONTypes(schema.type);
      const hasNull = types.includes("null");
      if (hasNull) {
        if (schema.nullable === false)
          throw new Error("type: null contradicts nullable: false");
      } else {
        if (!types.length && schema.nullable !== void 0) {
          throw new Error('"nullable" cannot be used without "type"');
        }
        if (schema.nullable === true)
          types.push("null");
      }
      return types;
    }
    exports.getSchemaTypes = getSchemaTypes;
    function getJSONTypes(ts) {
      const types = Array.isArray(ts) ? ts : ts ? [ts] : [];
      if (types.every(rules_1.isJSONType))
        return types;
      throw new Error("type must be JSONType or JSONType[]: " + types.join(","));
    }
    exports.getJSONTypes = getJSONTypes;
    function coerceAndCheckDataType(it, types) {
      const { gen, data, opts } = it;
      const coerceTo = coerceToTypes(types, opts.coerceTypes);
      const checkTypes = types.length > 0 && !(coerceTo.length === 0 && types.length === 1 && (0, applicability_1.schemaHasRulesForType)(it, types[0]));
      if (checkTypes) {
        const wrongType = checkDataTypes(types, data, opts.strictNumbers, DataType.Wrong);
        gen.if(wrongType, () => {
          if (coerceTo.length)
            coerceData(it, types, coerceTo);
          else
            reportTypeError(it);
        });
      }
      return checkTypes;
    }
    exports.coerceAndCheckDataType = coerceAndCheckDataType;
    var COERCIBLE = /* @__PURE__ */ new Set(["string", "number", "integer", "boolean", "null"]);
    function coerceToTypes(types, coerceTypes) {
      return coerceTypes ? types.filter((t) => COERCIBLE.has(t) || coerceTypes === "array" && t === "array") : [];
    }
    function coerceData(it, types, coerceTo) {
      const { gen, data, opts } = it;
      const dataType = gen.let("dataType", (0, codegen_1._)`typeof ${data}`);
      const coerced = gen.let("coerced", (0, codegen_1._)`undefined`);
      if (opts.coerceTypes === "array") {
        gen.if((0, codegen_1._)`${dataType} == 'object' && Array.isArray(${data}) && ${data}.length == 1`, () => gen.assign(data, (0, codegen_1._)`${data}[0]`).assign(dataType, (0, codegen_1._)`typeof ${data}`).if(checkDataTypes(types, data, opts.strictNumbers), () => gen.assign(coerced, data)));
      }
      gen.if((0, codegen_1._)`${coerced} !== undefined`);
      for (const t of coerceTo) {
        if (COERCIBLE.has(t) || t === "array" && opts.coerceTypes === "array") {
          coerceSpecificType(t);
        }
      }
      gen.else();
      reportTypeError(it);
      gen.endIf();
      gen.if((0, codegen_1._)`${coerced} !== undefined`, () => {
        gen.assign(data, coerced);
        assignParentData(it, coerced);
      });
      function coerceSpecificType(t) {
        switch (t) {
          case "string":
            gen.elseIf((0, codegen_1._)`${dataType} == "number" || ${dataType} == "boolean"`).assign(coerced, (0, codegen_1._)`"" + ${data}`).elseIf((0, codegen_1._)`${data} === null`).assign(coerced, (0, codegen_1._)`""`);
            return;
          case "number":
            gen.elseIf((0, codegen_1._)`${dataType} == "boolean" || ${data} === null
              || (${dataType} == "string" && ${data} && ${data} == +${data})`).assign(coerced, (0, codegen_1._)`+${data}`);
            return;
          case "integer":
            gen.elseIf((0, codegen_1._)`${dataType} === "boolean" || ${data} === null
              || (${dataType} === "string" && ${data} && ${data} == +${data} && !(${data} % 1))`).assign(coerced, (0, codegen_1._)`+${data}`);
            return;
          case "boolean":
            gen.elseIf((0, codegen_1._)`${data} === "false" || ${data} === 0 || ${data} === null`).assign(coerced, false).elseIf((0, codegen_1._)`${data} === "true" || ${data} === 1`).assign(coerced, true);
            return;
          case "null":
            gen.elseIf((0, codegen_1._)`${data} === "" || ${data} === 0 || ${data} === false`);
            gen.assign(coerced, null);
            return;
          case "array":
            gen.elseIf((0, codegen_1._)`${dataType} === "string" || ${dataType} === "number"
              || ${dataType} === "boolean" || ${data} === null`).assign(coerced, (0, codegen_1._)`[${data}]`);
        }
      }
    }
    function assignParentData({ gen, parentData, parentDataProperty }, expr) {
      gen.if((0, codegen_1._)`${parentData} !== undefined`, () => gen.assign((0, codegen_1._)`${parentData}[${parentDataProperty}]`, expr));
    }
    function checkDataType(dataType, data, strictNums, correct = DataType.Correct) {
      const EQ = correct === DataType.Correct ? codegen_1.operators.EQ : codegen_1.operators.NEQ;
      let cond;
      switch (dataType) {
        case "null":
          return (0, codegen_1._)`${data} ${EQ} null`;
        case "array":
          cond = (0, codegen_1._)`Array.isArray(${data})`;
          break;
        case "object":
          cond = (0, codegen_1._)`${data} && typeof ${data} == "object" && !Array.isArray(${data})`;
          break;
        case "integer":
          cond = numCond((0, codegen_1._)`!(${data} % 1) && !isNaN(${data})`);
          break;
        case "number":
          cond = numCond();
          break;
        default:
          return (0, codegen_1._)`typeof ${data} ${EQ} ${dataType}`;
      }
      return correct === DataType.Correct ? cond : (0, codegen_1.not)(cond);
      function numCond(_cond = codegen_1.nil) {
        return (0, codegen_1.and)((0, codegen_1._)`typeof ${data} == "number"`, _cond, strictNums ? (0, codegen_1._)`isFinite(${data})` : codegen_1.nil);
      }
    }
    exports.checkDataType = checkDataType;
    function checkDataTypes(dataTypes, data, strictNums, correct) {
      if (dataTypes.length === 1) {
        return checkDataType(dataTypes[0], data, strictNums, correct);
      }
      let cond;
      const types = (0, util_1.toHash)(dataTypes);
      if (types.array && types.object) {
        const notObj = (0, codegen_1._)`typeof ${data} != "object"`;
        cond = types.null ? notObj : (0, codegen_1._)`!${data} || ${notObj}`;
        delete types.null;
        delete types.array;
        delete types.object;
      } else {
        cond = codegen_1.nil;
      }
      if (types.number)
        delete types.integer;
      for (const t in types)
        cond = (0, codegen_1.and)(cond, checkDataType(t, data, strictNums, correct));
      return cond;
    }
    exports.checkDataTypes = checkDataTypes;
    var typeError = {
      message: ({ schema }) => `must be ${schema}`,
      params: ({ schema, schemaValue }) => typeof schema == "string" ? (0, codegen_1._)`{type: ${schema}}` : (0, codegen_1._)`{type: ${schemaValue}}`
    };
    function reportTypeError(it) {
      const cxt = getTypeErrorContext(it);
      (0, errors_1.reportError)(cxt, typeError);
    }
    exports.reportTypeError = reportTypeError;
    function getTypeErrorContext(it) {
      const { gen, data, schema } = it;
      const schemaCode = (0, util_1.schemaRefOrVal)(it, schema, "type");
      return {
        gen,
        keyword: "type",
        data,
        schema: schema.type,
        schemaCode,
        schemaValue: schemaCode,
        parentSchema: schema,
        params: {},
        it
      };
    }
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/compile/validate/defaults.js
var require_defaults = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/compile/validate/defaults.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    exports.assignDefaults = void 0;
    var codegen_1 = require_codegen();
    var util_1 = require_util();
    function assignDefaults(it, ty) {
      const { properties, items } = it.schema;
      if (ty === "object" && properties) {
        for (const key in properties) {
          assignDefault(it, key, properties[key].default);
        }
      } else if (ty === "array" && Array.isArray(items)) {
        items.forEach((sch, i) => assignDefault(it, i, sch.default));
      }
    }
    exports.assignDefaults = assignDefaults;
    function assignDefault(it, prop, defaultValue) {
      const { gen, compositeRule, data, opts } = it;
      if (defaultValue === void 0)
        return;
      const childData = (0, codegen_1._)`${data}${(0, codegen_1.getProperty)(prop)}`;
      if (compositeRule) {
        (0, util_1.checkStrictMode)(it, `default is ignored for: ${childData}`);
        return;
      }
      let condition = (0, codegen_1._)`${childData} === undefined`;
      if (opts.useDefaults === "empty") {
        condition = (0, codegen_1._)`${condition} || ${childData} === null || ${childData} === ""`;
      }
      gen.if(condition, (0, codegen_1._)`${childData} = ${(0, codegen_1.stringify)(defaultValue)}`);
    }
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/code.js
var require_code2 = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/code.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    exports.validateUnion = exports.validateArray = exports.usePattern = exports.callValidateCode = exports.schemaProperties = exports.allSchemaProperties = exports.noPropertyInData = exports.propertyInData = exports.isOwnProperty = exports.hasPropFunc = exports.reportMissingProp = exports.checkMissingProp = exports.checkReportMissingProp = void 0;
    var codegen_1 = require_codegen();
    var util_1 = require_util();
    var names_1 = require_names();
    var util_2 = require_util();
    function checkReportMissingProp(cxt, prop) {
      const { gen, data, it } = cxt;
      gen.if(noPropertyInData(gen, data, prop, it.opts.ownProperties), () => {
        cxt.setParams({ missingProperty: (0, codegen_1._)`${prop}` }, true);
        cxt.error();
      });
    }
    exports.checkReportMissingProp = checkReportMissingProp;
    function checkMissingProp({ gen, data, it: { opts } }, properties, missing) {
      return (0, codegen_1.or)(...properties.map((prop) => (0, codegen_1.and)(noPropertyInData(gen, data, prop, opts.ownProperties), (0, codegen_1._)`${missing} = ${prop}`)));
    }
    exports.checkMissingProp = checkMissingProp;
    function reportMissingProp(cxt, missing) {
      cxt.setParams({ missingProperty: missing }, true);
      cxt.error();
    }
    exports.reportMissingProp = reportMissingProp;
    function hasPropFunc(gen) {
      return gen.scopeValue("func", {
        // eslint-disable-next-line @typescript-eslint/unbound-method
        ref: Object.prototype.hasOwnProperty,
        code: (0, codegen_1._)`Object.prototype.hasOwnProperty`
      });
    }
    exports.hasPropFunc = hasPropFunc;
    function isOwnProperty(gen, data, property) {
      return (0, codegen_1._)`${hasPropFunc(gen)}.call(${data}, ${property})`;
    }
    exports.isOwnProperty = isOwnProperty;
    function propertyInData(gen, data, property, ownProperties) {
      const cond = (0, codegen_1._)`${data}${(0, codegen_1.getProperty)(property)} !== undefined`;
      return ownProperties ? (0, codegen_1._)`${cond} && ${isOwnProperty(gen, data, property)}` : cond;
    }
    exports.propertyInData = propertyInData;
    function noPropertyInData(gen, data, property, ownProperties) {
      const cond = (0, codegen_1._)`${data}${(0, codegen_1.getProperty)(property)} === undefined`;
      return ownProperties ? (0, codegen_1.or)(cond, (0, codegen_1.not)(isOwnProperty(gen, data, property))) : cond;
    }
    exports.noPropertyInData = noPropertyInData;
    function allSchemaProperties(schemaMap) {
      return schemaMap ? Object.keys(schemaMap).filter((p) => p !== "__proto__") : [];
    }
    exports.allSchemaProperties = allSchemaProperties;
    function schemaProperties(it, schemaMap) {
      return allSchemaProperties(schemaMap).filter((p) => !(0, util_1.alwaysValidSchema)(it, schemaMap[p]));
    }
    exports.schemaProperties = schemaProperties;
    function callValidateCode({ schemaCode, data, it: { gen, topSchemaRef, schemaPath, errorPath }, it }, func, context, passSchema) {
      const dataAndSchema = passSchema ? (0, codegen_1._)`${schemaCode}, ${data}, ${topSchemaRef}${schemaPath}` : data;
      const valCxt = [
        [names_1.default.instancePath, (0, codegen_1.strConcat)(names_1.default.instancePath, errorPath)],
        [names_1.default.parentData, it.parentData],
        [names_1.default.parentDataProperty, it.parentDataProperty],
        [names_1.default.rootData, names_1.default.rootData]
      ];
      if (it.opts.dynamicRef)
        valCxt.push([names_1.default.dynamicAnchors, names_1.default.dynamicAnchors]);
      const args = (0, codegen_1._)`${dataAndSchema}, ${gen.object(...valCxt)}`;
      return context !== codegen_1.nil ? (0, codegen_1._)`${func}.call(${context}, ${args})` : (0, codegen_1._)`${func}(${args})`;
    }
    exports.callValidateCode = callValidateCode;
    var newRegExp = (0, codegen_1._)`new RegExp`;
    function usePattern({ gen, it: { opts } }, pattern) {
      const u = opts.unicodeRegExp ? "u" : "";
      const { regExp } = opts.code;
      const rx = regExp(pattern, u);
      return gen.scopeValue("pattern", {
        key: rx.toString(),
        ref: rx,
        code: (0, codegen_1._)`${regExp.code === "new RegExp" ? newRegExp : (0, util_2.useFunc)(gen, regExp)}(${pattern}, ${u})`
      });
    }
    exports.usePattern = usePattern;
    function validateArray(cxt) {
      const { gen, data, keyword, it } = cxt;
      const valid = gen.name("valid");
      if (it.allErrors) {
        const validArr = gen.let("valid", true);
        validateItems(() => gen.assign(validArr, false));
        return validArr;
      }
      gen.var(valid, true);
      validateItems(() => gen.break());
      return valid;
      function validateItems(notValid) {
        const len = gen.const("len", (0, codegen_1._)`${data}.length`);
        gen.forRange("i", 0, len, (i) => {
          cxt.subschema({
            keyword,
            dataProp: i,
            dataPropType: util_1.Type.Num
          }, valid);
          gen.if((0, codegen_1.not)(valid), notValid);
        });
      }
    }
    exports.validateArray = validateArray;
    function validateUnion(cxt) {
      const { gen, schema, keyword, it } = cxt;
      if (!Array.isArray(schema))
        throw new Error("ajv implementation error");
      const alwaysValid = schema.some((sch) => (0, util_1.alwaysValidSchema)(it, sch));
      if (alwaysValid && !it.opts.unevaluated)
        return;
      const valid = gen.let("valid", false);
      const schValid = gen.name("_valid");
      gen.block(() => schema.forEach((_sch, i) => {
        const schCxt = cxt.subschema({
          keyword,
          schemaProp: i,
          compositeRule: true
        }, schValid);
        gen.assign(valid, (0, codegen_1._)`${valid} || ${schValid}`);
        const merged = cxt.mergeValidEvaluated(schCxt, schValid);
        if (!merged)
          gen.if((0, codegen_1.not)(valid));
      }));
      cxt.result(valid, () => cxt.reset(), () => cxt.error(true));
    }
    exports.validateUnion = validateUnion;
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/compile/validate/keyword.js
var require_keyword = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/compile/validate/keyword.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    exports.validateKeywordUsage = exports.validSchemaType = exports.funcKeywordCode = exports.macroKeywordCode = void 0;
    var codegen_1 = require_codegen();
    var names_1 = require_names();
    var code_1 = require_code2();
    var errors_1 = require_errors();
    function macroKeywordCode(cxt, def) {
      const { gen, keyword, schema, parentSchema, it } = cxt;
      const macroSchema = def.macro.call(it.self, schema, parentSchema, it);
      const schemaRef = useKeyword(gen, keyword, macroSchema);
      if (it.opts.validateSchema !== false)
        it.self.validateSchema(macroSchema, true);
      const valid = gen.name("valid");
      cxt.subschema({
        schema: macroSchema,
        schemaPath: codegen_1.nil,
        errSchemaPath: `${it.errSchemaPath}/${keyword}`,
        topSchemaRef: schemaRef,
        compositeRule: true
      }, valid);
      cxt.pass(valid, () => cxt.error(true));
    }
    exports.macroKeywordCode = macroKeywordCode;
    function funcKeywordCode(cxt, def) {
      var _a;
      const { gen, keyword, schema, parentSchema, $data, it } = cxt;
      checkAsyncKeyword(it, def);
      const validate = !$data && def.compile ? def.compile.call(it.self, schema, parentSchema, it) : def.validate;
      const validateRef = useKeyword(gen, keyword, validate);
      const valid = gen.let("valid");
      cxt.block$data(valid, validateKeyword);
      cxt.ok((_a = def.valid) !== null && _a !== void 0 ? _a : valid);
      function validateKeyword() {
        if (def.errors === false) {
          assignValid();
          if (def.modifying)
            modifyData(cxt);
          reportErrs(() => cxt.error());
        } else {
          const ruleErrs = def.async ? validateAsync() : validateSync();
          if (def.modifying)
            modifyData(cxt);
          reportErrs(() => addErrs(cxt, ruleErrs));
        }
      }
      function validateAsync() {
        const ruleErrs = gen.let("ruleErrs", null);
        gen.try(() => assignValid((0, codegen_1._)`await `), (e) => gen.assign(valid, false).if((0, codegen_1._)`${e} instanceof ${it.ValidationError}`, () => gen.assign(ruleErrs, (0, codegen_1._)`${e}.errors`), () => gen.throw(e)));
        return ruleErrs;
      }
      function validateSync() {
        const validateErrs = (0, codegen_1._)`${validateRef}.errors`;
        gen.assign(validateErrs, null);
        assignValid(codegen_1.nil);
        return validateErrs;
      }
      function assignValid(_await = def.async ? (0, codegen_1._)`await ` : codegen_1.nil) {
        const passCxt = it.opts.passContext ? names_1.default.this : names_1.default.self;
        const passSchema = !("compile" in def && !$data || def.schema === false);
        gen.assign(valid, (0, codegen_1._)`${_await}${(0, code_1.callValidateCode)(cxt, validateRef, passCxt, passSchema)}`, def.modifying);
      }
      function reportErrs(errors) {
        var _a2;
        gen.if((0, codegen_1.not)((_a2 = def.valid) !== null && _a2 !== void 0 ? _a2 : valid), errors);
      }
    }
    exports.funcKeywordCode = funcKeywordCode;
    function modifyData(cxt) {
      const { gen, data, it } = cxt;
      gen.if(it.parentData, () => gen.assign(data, (0, codegen_1._)`${it.parentData}[${it.parentDataProperty}]`));
    }
    function addErrs(cxt, errs) {
      const { gen } = cxt;
      gen.if((0, codegen_1._)`Array.isArray(${errs})`, () => {
        gen.assign(names_1.default.vErrors, (0, codegen_1._)`${names_1.default.vErrors} === null ? ${errs} : ${names_1.default.vErrors}.concat(${errs})`).assign(names_1.default.errors, (0, codegen_1._)`${names_1.default.vErrors}.length`);
        (0, errors_1.extendErrors)(cxt);
      }, () => cxt.error());
    }
    function checkAsyncKeyword({ schemaEnv }, def) {
      if (def.async && !schemaEnv.$async)
        throw new Error("async keyword in sync schema");
    }
    function useKeyword(gen, keyword, result) {
      if (result === void 0)
        throw new Error(`keyword "${keyword}" failed to compile`);
      return gen.scopeValue("keyword", typeof result == "function" ? { ref: result } : { ref: result, code: (0, codegen_1.stringify)(result) });
    }
    function validSchemaType(schema, schemaType, allowUndefined = false) {
      return !schemaType.length || schemaType.some((st) => st === "array" ? Array.isArray(schema) : st === "object" ? schema && typeof schema == "object" && !Array.isArray(schema) : typeof schema == st || allowUndefined && typeof schema == "undefined");
    }
    exports.validSchemaType = validSchemaType;
    function validateKeywordUsage({ schema, opts, self, errSchemaPath }, def, keyword) {
      if (Array.isArray(def.keyword) ? !def.keyword.includes(keyword) : def.keyword !== keyword) {
        throw new Error("ajv implementation error");
      }
      const deps = def.dependencies;
      if (deps === null || deps === void 0 ? void 0 : deps.some((kwd) => !Object.prototype.hasOwnProperty.call(schema, kwd))) {
        throw new Error(`parent schema must have dependencies of ${keyword}: ${deps.join(",")}`);
      }
      if (def.validateSchema) {
        const valid = def.validateSchema(schema[keyword]);
        if (!valid) {
          const msg = `keyword "${keyword}" value is invalid at path "${errSchemaPath}": ` + self.errorsText(def.validateSchema.errors);
          if (opts.validateSchema === "log")
            self.logger.error(msg);
          else
            throw new Error(msg);
        }
      }
    }
    exports.validateKeywordUsage = validateKeywordUsage;
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/compile/validate/subschema.js
var require_subschema = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/compile/validate/subschema.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    exports.extendSubschemaMode = exports.extendSubschemaData = exports.getSubschema = void 0;
    var codegen_1 = require_codegen();
    var util_1 = require_util();
    function getSubschema(it, { keyword, schemaProp, schema, schemaPath, errSchemaPath, topSchemaRef }) {
      if (keyword !== void 0 && schema !== void 0) {
        throw new Error('both "keyword" and "schema" passed, only one allowed');
      }
      if (keyword !== void 0) {
        const sch = it.schema[keyword];
        return schemaProp === void 0 ? {
          schema: sch,
          schemaPath: (0, codegen_1._)`${it.schemaPath}${(0, codegen_1.getProperty)(keyword)}`,
          errSchemaPath: `${it.errSchemaPath}/${keyword}`
        } : {
          schema: sch[schemaProp],
          schemaPath: (0, codegen_1._)`${it.schemaPath}${(0, codegen_1.getProperty)(keyword)}${(0, codegen_1.getProperty)(schemaProp)}`,
          errSchemaPath: `${it.errSchemaPath}/${keyword}/${(0, util_1.escapeFragment)(schemaProp)}`
        };
      }
      if (schema !== void 0) {
        if (schemaPath === void 0 || errSchemaPath === void 0 || topSchemaRef === void 0) {
          throw new Error('"schemaPath", "errSchemaPath" and "topSchemaRef" are required with "schema"');
        }
        return {
          schema,
          schemaPath,
          topSchemaRef,
          errSchemaPath
        };
      }
      throw new Error('either "keyword" or "schema" must be passed');
    }
    exports.getSubschema = getSubschema;
    function extendSubschemaData(subschema, it, { dataProp, dataPropType: dpType, data, dataTypes, propertyName }) {
      if (data !== void 0 && dataProp !== void 0) {
        throw new Error('both "data" and "dataProp" passed, only one allowed');
      }
      const { gen } = it;
      if (dataProp !== void 0) {
        const { errorPath, dataPathArr, opts } = it;
        const nextData = gen.let("data", (0, codegen_1._)`${it.data}${(0, codegen_1.getProperty)(dataProp)}`, true);
        dataContextProps(nextData);
        subschema.errorPath = (0, codegen_1.str)`${errorPath}${(0, util_1.getErrorPath)(dataProp, dpType, opts.jsPropertySyntax)}`;
        subschema.parentDataProperty = (0, codegen_1._)`${dataProp}`;
        subschema.dataPathArr = [...dataPathArr, subschema.parentDataProperty];
      }
      if (data !== void 0) {
        const nextData = data instanceof codegen_1.Name ? data : gen.let("data", data, true);
        dataContextProps(nextData);
        if (propertyName !== void 0)
          subschema.propertyName = propertyName;
      }
      if (dataTypes)
        subschema.dataTypes = dataTypes;
      function dataContextProps(_nextData) {
        subschema.data = _nextData;
        subschema.dataLevel = it.dataLevel + 1;
        subschema.dataTypes = [];
        it.definedProperties = /* @__PURE__ */ new Set();
        subschema.parentData = it.data;
        subschema.dataNames = [...it.dataNames, _nextData];
      }
    }
    exports.extendSubschemaData = extendSubschemaData;
    function extendSubschemaMode(subschema, { jtdDiscriminator, jtdMetadata, compositeRule, createErrors, allErrors }) {
      if (compositeRule !== void 0)
        subschema.compositeRule = compositeRule;
      if (createErrors !== void 0)
        subschema.createErrors = createErrors;
      if (allErrors !== void 0)
        subschema.allErrors = allErrors;
      subschema.jtdDiscriminator = jtdDiscriminator;
      subschema.jtdMetadata = jtdMetadata;
    }
    exports.extendSubschemaMode = extendSubschemaMode;
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/fast-deep-equal/index.js
var require_fast_deep_equal = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/fast-deep-equal/index.js"(exports, module) {
    "use strict";
    module.exports = function equal(a, b) {
      if (a === b) return true;
      if (a && b && typeof a == "object" && typeof b == "object") {
        if (a.constructor !== b.constructor) return false;
        var length, i, keys;
        if (Array.isArray(a)) {
          length = a.length;
          if (length != b.length) return false;
          for (i = length; i-- !== 0; )
            if (!equal(a[i], b[i])) return false;
          return true;
        }
        if (a.constructor === RegExp) return a.source === b.source && a.flags === b.flags;
        if (a.valueOf !== Object.prototype.valueOf) return a.valueOf() === b.valueOf();
        if (a.toString !== Object.prototype.toString) return a.toString() === b.toString();
        keys = Object.keys(a);
        length = keys.length;
        if (length !== Object.keys(b).length) return false;
        for (i = length; i-- !== 0; )
          if (!Object.prototype.hasOwnProperty.call(b, keys[i])) return false;
        for (i = length; i-- !== 0; ) {
          var key = keys[i];
          if (!equal(a[key], b[key])) return false;
        }
        return true;
      }
      return a !== a && b !== b;
    };
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/json-schema-traverse/index.js
var require_json_schema_traverse = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/json-schema-traverse/index.js"(exports, module) {
    "use strict";
    var traverse = module.exports = function(schema, opts, cb) {
      if (typeof opts == "function") {
        cb = opts;
        opts = {};
      }
      cb = opts.cb || cb;
      var pre = typeof cb == "function" ? cb : cb.pre || function() {
      };
      var post = cb.post || function() {
      };
      _traverse(opts, pre, post, schema, "", schema);
    };
    traverse.keywords = {
      additionalItems: true,
      items: true,
      contains: true,
      additionalProperties: true,
      propertyNames: true,
      not: true,
      if: true,
      then: true,
      else: true
    };
    traverse.arrayKeywords = {
      items: true,
      allOf: true,
      anyOf: true,
      oneOf: true
    };
    traverse.propsKeywords = {
      $defs: true,
      definitions: true,
      properties: true,
      patternProperties: true,
      dependencies: true
    };
    traverse.skipKeywords = {
      default: true,
      enum: true,
      const: true,
      required: true,
      maximum: true,
      minimum: true,
      exclusiveMaximum: true,
      exclusiveMinimum: true,
      multipleOf: true,
      maxLength: true,
      minLength: true,
      pattern: true,
      format: true,
      maxItems: true,
      minItems: true,
      uniqueItems: true,
      maxProperties: true,
      minProperties: true
    };
    function _traverse(opts, pre, post, schema, jsonPtr, rootSchema, parentJsonPtr, parentKeyword, parentSchema, keyIndex) {
      if (schema && typeof schema == "object" && !Array.isArray(schema)) {
        pre(schema, jsonPtr, rootSchema, parentJsonPtr, parentKeyword, parentSchema, keyIndex);
        for (var key in schema) {
          var sch = schema[key];
          if (Array.isArray(sch)) {
            if (key in traverse.arrayKeywords) {
              for (var i = 0; i < sch.length; i++)
                _traverse(opts, pre, post, sch[i], jsonPtr + "/" + key + "/" + i, rootSchema, jsonPtr, key, schema, i);
            }
          } else if (key in traverse.propsKeywords) {
            if (sch && typeof sch == "object") {
              for (var prop in sch)
                _traverse(opts, pre, post, sch[prop], jsonPtr + "/" + key + "/" + escapeJsonPtr(prop), rootSchema, jsonPtr, key, schema, prop);
            }
          } else if (key in traverse.keywords || opts.allKeys && !(key in traverse.skipKeywords)) {
            _traverse(opts, pre, post, sch, jsonPtr + "/" + key, rootSchema, jsonPtr, key, schema);
          }
        }
        post(schema, jsonPtr, rootSchema, parentJsonPtr, parentKeyword, parentSchema, keyIndex);
      }
    }
    function escapeJsonPtr(str) {
      return str.replace(/~/g, "~0").replace(/\//g, "~1");
    }
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/compile/resolve.js
var require_resolve = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/compile/resolve.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    exports.getSchemaRefs = exports.resolveUrl = exports.normalizeId = exports._getFullPath = exports.getFullPath = exports.inlineRef = void 0;
    var util_1 = require_util();
    var equal = require_fast_deep_equal();
    var traverse = require_json_schema_traverse();
    var SIMPLE_INLINED = /* @__PURE__ */ new Set([
      "type",
      "format",
      "pattern",
      "maxLength",
      "minLength",
      "maxProperties",
      "minProperties",
      "maxItems",
      "minItems",
      "maximum",
      "minimum",
      "uniqueItems",
      "multipleOf",
      "required",
      "enum",
      "const"
    ]);
    function inlineRef(schema, limit = true) {
      if (typeof schema == "boolean")
        return true;
      if (limit === true)
        return !hasRef(schema);
      if (!limit)
        return false;
      return countKeys(schema) <= limit;
    }
    exports.inlineRef = inlineRef;
    var REF_KEYWORDS = /* @__PURE__ */ new Set([
      "$ref",
      "$recursiveRef",
      "$recursiveAnchor",
      "$dynamicRef",
      "$dynamicAnchor"
    ]);
    function hasRef(schema) {
      for (const key in schema) {
        if (REF_KEYWORDS.has(key))
          return true;
        const sch = schema[key];
        if (Array.isArray(sch) && sch.some(hasRef))
          return true;
        if (typeof sch == "object" && hasRef(sch))
          return true;
      }
      return false;
    }
    function countKeys(schema) {
      let count = 0;
      for (const key in schema) {
        if (key === "$ref")
          return Infinity;
        count++;
        if (SIMPLE_INLINED.has(key))
          continue;
        if (typeof schema[key] == "object") {
          (0, util_1.eachItem)(schema[key], (sch) => count += countKeys(sch));
        }
        if (count === Infinity)
          return Infinity;
      }
      return count;
    }
    function getFullPath(resolver, id = "", normalize) {
      if (normalize !== false)
        id = normalizeId(id);
      const p = resolver.parse(id);
      return _getFullPath(resolver, p);
    }
    exports.getFullPath = getFullPath;
    function _getFullPath(resolver, p) {
      const serialized = resolver.serialize(p);
      return serialized.split("#")[0] + "#";
    }
    exports._getFullPath = _getFullPath;
    var TRAILING_SLASH_HASH = /#\/?$/;
    function normalizeId(id) {
      return id ? id.replace(TRAILING_SLASH_HASH, "") : "";
    }
    exports.normalizeId = normalizeId;
    function resolveUrl(resolver, baseId, id) {
      id = normalizeId(id);
      return resolver.resolve(baseId, id);
    }
    exports.resolveUrl = resolveUrl;
    var ANCHOR = /^[a-z_][-a-z0-9._]*$/i;
    function getSchemaRefs(schema, baseId) {
      if (typeof schema == "boolean")
        return {};
      const { schemaId, uriResolver } = this.opts;
      const schId = normalizeId(schema[schemaId] || baseId);
      const baseIds = { "": schId };
      const pathPrefix = getFullPath(uriResolver, schId, false);
      const localRefs = {};
      const schemaRefs = /* @__PURE__ */ new Set();
      traverse(schema, { allKeys: true }, (sch, jsonPtr, _, parentJsonPtr) => {
        if (parentJsonPtr === void 0)
          return;
        const fullPath = pathPrefix + jsonPtr;
        let innerBaseId = baseIds[parentJsonPtr];
        if (typeof sch[schemaId] == "string")
          innerBaseId = addRef.call(this, sch[schemaId]);
        addAnchor.call(this, sch.$anchor);
        addAnchor.call(this, sch.$dynamicAnchor);
        baseIds[jsonPtr] = innerBaseId;
        function addRef(ref) {
          const _resolve = this.opts.uriResolver.resolve;
          ref = normalizeId(innerBaseId ? _resolve(innerBaseId, ref) : ref);
          if (schemaRefs.has(ref))
            throw ambiguos(ref);
          schemaRefs.add(ref);
          let schOrRef = this.refs[ref];
          if (typeof schOrRef == "string")
            schOrRef = this.refs[schOrRef];
          if (typeof schOrRef == "object") {
            checkAmbiguosRef(sch, schOrRef.schema, ref);
          } else if (ref !== normalizeId(fullPath)) {
            if (ref[0] === "#") {
              checkAmbiguosRef(sch, localRefs[ref], ref);
              localRefs[ref] = sch;
            } else {
              this.refs[ref] = fullPath;
            }
          }
          return ref;
        }
        function addAnchor(anchor) {
          if (typeof anchor == "string") {
            if (!ANCHOR.test(anchor))
              throw new Error(`invalid anchor "${anchor}"`);
            addRef.call(this, `#${anchor}`);
          }
        }
      });
      return localRefs;
      function checkAmbiguosRef(sch1, sch2, ref) {
        if (sch2 !== void 0 && !equal(sch1, sch2))
          throw ambiguos(ref);
      }
      function ambiguos(ref) {
        return new Error(`reference "${ref}" resolves to more than one schema`);
      }
    }
    exports.getSchemaRefs = getSchemaRefs;
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/compile/validate/index.js
var require_validate = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/compile/validate/index.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    exports.getData = exports.KeywordCxt = exports.validateFunctionCode = void 0;
    var boolSchema_1 = require_boolSchema();
    var dataType_1 = require_dataType();
    var applicability_1 = require_applicability();
    var dataType_2 = require_dataType();
    var defaults_1 = require_defaults();
    var keyword_1 = require_keyword();
    var subschema_1 = require_subschema();
    var codegen_1 = require_codegen();
    var names_1 = require_names();
    var resolve_1 = require_resolve();
    var util_1 = require_util();
    var errors_1 = require_errors();
    function validateFunctionCode(it) {
      if (isSchemaObj(it)) {
        checkKeywords(it);
        if (schemaCxtHasRules(it)) {
          topSchemaObjCode(it);
          return;
        }
      }
      validateFunction(it, () => (0, boolSchema_1.topBoolOrEmptySchema)(it));
    }
    exports.validateFunctionCode = validateFunctionCode;
    function validateFunction({ gen, validateName, schema, schemaEnv, opts }, body) {
      if (opts.code.es5) {
        gen.func(validateName, (0, codegen_1._)`${names_1.default.data}, ${names_1.default.valCxt}`, schemaEnv.$async, () => {
          gen.code((0, codegen_1._)`"use strict"; ${funcSourceUrl(schema, opts)}`);
          destructureValCxtES5(gen, opts);
          gen.code(body);
        });
      } else {
        gen.func(validateName, (0, codegen_1._)`${names_1.default.data}, ${destructureValCxt(opts)}`, schemaEnv.$async, () => gen.code(funcSourceUrl(schema, opts)).code(body));
      }
    }
    function destructureValCxt(opts) {
      return (0, codegen_1._)`{${names_1.default.instancePath}="", ${names_1.default.parentData}, ${names_1.default.parentDataProperty}, ${names_1.default.rootData}=${names_1.default.data}${opts.dynamicRef ? (0, codegen_1._)`, ${names_1.default.dynamicAnchors}={}` : codegen_1.nil}}={}`;
    }
    function destructureValCxtES5(gen, opts) {
      gen.if(names_1.default.valCxt, () => {
        gen.var(names_1.default.instancePath, (0, codegen_1._)`${names_1.default.valCxt}.${names_1.default.instancePath}`);
        gen.var(names_1.default.parentData, (0, codegen_1._)`${names_1.default.valCxt}.${names_1.default.parentData}`);
        gen.var(names_1.default.parentDataProperty, (0, codegen_1._)`${names_1.default.valCxt}.${names_1.default.parentDataProperty}`);
        gen.var(names_1.default.rootData, (0, codegen_1._)`${names_1.default.valCxt}.${names_1.default.rootData}`);
        if (opts.dynamicRef)
          gen.var(names_1.default.dynamicAnchors, (0, codegen_1._)`${names_1.default.valCxt}.${names_1.default.dynamicAnchors}`);
      }, () => {
        gen.var(names_1.default.instancePath, (0, codegen_1._)`""`);
        gen.var(names_1.default.parentData, (0, codegen_1._)`undefined`);
        gen.var(names_1.default.parentDataProperty, (0, codegen_1._)`undefined`);
        gen.var(names_1.default.rootData, names_1.default.data);
        if (opts.dynamicRef)
          gen.var(names_1.default.dynamicAnchors, (0, codegen_1._)`{}`);
      });
    }
    function topSchemaObjCode(it) {
      const { schema, opts, gen } = it;
      validateFunction(it, () => {
        if (opts.$comment && schema.$comment)
          commentKeyword(it);
        checkNoDefault(it);
        gen.let(names_1.default.vErrors, null);
        gen.let(names_1.default.errors, 0);
        if (opts.unevaluated)
          resetEvaluated(it);
        typeAndKeywords(it);
        returnResults(it);
      });
      return;
    }
    function resetEvaluated(it) {
      const { gen, validateName } = it;
      it.evaluated = gen.const("evaluated", (0, codegen_1._)`${validateName}.evaluated`);
      gen.if((0, codegen_1._)`${it.evaluated}.dynamicProps`, () => gen.assign((0, codegen_1._)`${it.evaluated}.props`, (0, codegen_1._)`undefined`));
      gen.if((0, codegen_1._)`${it.evaluated}.dynamicItems`, () => gen.assign((0, codegen_1._)`${it.evaluated}.items`, (0, codegen_1._)`undefined`));
    }
    function funcSourceUrl(schema, opts) {
      const schId = typeof schema == "object" && schema[opts.schemaId];
      return schId && (opts.code.source || opts.code.process) ? (0, codegen_1._)`/*# sourceURL=${schId} */` : codegen_1.nil;
    }
    function subschemaCode(it, valid) {
      if (isSchemaObj(it)) {
        checkKeywords(it);
        if (schemaCxtHasRules(it)) {
          subSchemaObjCode(it, valid);
          return;
        }
      }
      (0, boolSchema_1.boolOrEmptySchema)(it, valid);
    }
    function schemaCxtHasRules({ schema, self }) {
      if (typeof schema == "boolean")
        return !schema;
      for (const key in schema)
        if (self.RULES.all[key])
          return true;
      return false;
    }
    function isSchemaObj(it) {
      return typeof it.schema != "boolean";
    }
    function subSchemaObjCode(it, valid) {
      const { schema, gen, opts } = it;
      if (opts.$comment && schema.$comment)
        commentKeyword(it);
      updateContext(it);
      checkAsyncSchema(it);
      const errsCount = gen.const("_errs", names_1.default.errors);
      typeAndKeywords(it, errsCount);
      gen.var(valid, (0, codegen_1._)`${errsCount} === ${names_1.default.errors}`);
    }
    function checkKeywords(it) {
      (0, util_1.checkUnknownRules)(it);
      checkRefsAndKeywords(it);
    }
    function typeAndKeywords(it, errsCount) {
      if (it.opts.jtd)
        return schemaKeywords(it, [], false, errsCount);
      const types = (0, dataType_1.getSchemaTypes)(it.schema);
      const checkedTypes = (0, dataType_1.coerceAndCheckDataType)(it, types);
      schemaKeywords(it, types, !checkedTypes, errsCount);
    }
    function checkRefsAndKeywords(it) {
      const { schema, errSchemaPath, opts, self } = it;
      if (schema.$ref && opts.ignoreKeywordsWithRef && (0, util_1.schemaHasRulesButRef)(schema, self.RULES)) {
        self.logger.warn(`$ref: keywords ignored in schema at path "${errSchemaPath}"`);
      }
    }
    function checkNoDefault(it) {
      const { schema, opts } = it;
      if (schema.default !== void 0 && opts.useDefaults && opts.strictSchema) {
        (0, util_1.checkStrictMode)(it, "default is ignored in the schema root");
      }
    }
    function updateContext(it) {
      const schId = it.schema[it.opts.schemaId];
      if (schId)
        it.baseId = (0, resolve_1.resolveUrl)(it.opts.uriResolver, it.baseId, schId);
    }
    function checkAsyncSchema(it) {
      if (it.schema.$async && !it.schemaEnv.$async)
        throw new Error("async schema in sync schema");
    }
    function commentKeyword({ gen, schemaEnv, schema, errSchemaPath, opts }) {
      const msg = schema.$comment;
      if (opts.$comment === true) {
        gen.code((0, codegen_1._)`${names_1.default.self}.logger.log(${msg})`);
      } else if (typeof opts.$comment == "function") {
        const schemaPath = (0, codegen_1.str)`${errSchemaPath}/$comment`;
        const rootName = gen.scopeValue("root", { ref: schemaEnv.root });
        gen.code((0, codegen_1._)`${names_1.default.self}.opts.$comment(${msg}, ${schemaPath}, ${rootName}.schema)`);
      }
    }
    function returnResults(it) {
      const { gen, schemaEnv, validateName, ValidationError, opts } = it;
      if (schemaEnv.$async) {
        gen.if((0, codegen_1._)`${names_1.default.errors} === 0`, () => gen.return(names_1.default.data), () => gen.throw((0, codegen_1._)`new ${ValidationError}(${names_1.default.vErrors})`));
      } else {
        gen.assign((0, codegen_1._)`${validateName}.errors`, names_1.default.vErrors);
        if (opts.unevaluated)
          assignEvaluated(it);
        gen.return((0, codegen_1._)`${names_1.default.errors} === 0`);
      }
    }
    function assignEvaluated({ gen, evaluated, props, items }) {
      if (props instanceof codegen_1.Name)
        gen.assign((0, codegen_1._)`${evaluated}.props`, props);
      if (items instanceof codegen_1.Name)
        gen.assign((0, codegen_1._)`${evaluated}.items`, items);
    }
    function schemaKeywords(it, types, typeErrors, errsCount) {
      const { gen, schema, data, allErrors, opts, self } = it;
      const { RULES } = self;
      if (schema.$ref && (opts.ignoreKeywordsWithRef || !(0, util_1.schemaHasRulesButRef)(schema, RULES))) {
        gen.block(() => keywordCode(it, "$ref", RULES.all.$ref.definition));
        return;
      }
      if (!opts.jtd)
        checkStrictTypes(it, types);
      gen.block(() => {
        for (const group of RULES.rules)
          groupKeywords(group);
        groupKeywords(RULES.post);
      });
      function groupKeywords(group) {
        if (!(0, applicability_1.shouldUseGroup)(schema, group))
          return;
        if (group.type) {
          gen.if((0, dataType_2.checkDataType)(group.type, data, opts.strictNumbers));
          iterateKeywords(it, group);
          if (types.length === 1 && types[0] === group.type && typeErrors) {
            gen.else();
            (0, dataType_2.reportTypeError)(it);
          }
          gen.endIf();
        } else {
          iterateKeywords(it, group);
        }
        if (!allErrors)
          gen.if((0, codegen_1._)`${names_1.default.errors} === ${errsCount || 0}`);
      }
    }
    function iterateKeywords(it, group) {
      const { gen, schema, opts: { useDefaults } } = it;
      if (useDefaults)
        (0, defaults_1.assignDefaults)(it, group.type);
      gen.block(() => {
        for (const rule of group.rules) {
          if ((0, applicability_1.shouldUseRule)(schema, rule)) {
            keywordCode(it, rule.keyword, rule.definition, group.type);
          }
        }
      });
    }
    function checkStrictTypes(it, types) {
      if (it.schemaEnv.meta || !it.opts.strictTypes)
        return;
      checkContextTypes(it, types);
      if (!it.opts.allowUnionTypes)
        checkMultipleTypes(it, types);
      checkKeywordTypes(it, it.dataTypes);
    }
    function checkContextTypes(it, types) {
      if (!types.length)
        return;
      if (!it.dataTypes.length) {
        it.dataTypes = types;
        return;
      }
      types.forEach((t) => {
        if (!includesType(it.dataTypes, t)) {
          strictTypesError(it, `type "${t}" not allowed by context "${it.dataTypes.join(",")}"`);
        }
      });
      narrowSchemaTypes(it, types);
    }
    function checkMultipleTypes(it, ts) {
      if (ts.length > 1 && !(ts.length === 2 && ts.includes("null"))) {
        strictTypesError(it, "use allowUnionTypes to allow union type keyword");
      }
    }
    function checkKeywordTypes(it, ts) {
      const rules = it.self.RULES.all;
      for (const keyword in rules) {
        const rule = rules[keyword];
        if (typeof rule == "object" && (0, applicability_1.shouldUseRule)(it.schema, rule)) {
          const { type } = rule.definition;
          if (type.length && !type.some((t) => hasApplicableType(ts, t))) {
            strictTypesError(it, `missing type "${type.join(",")}" for keyword "${keyword}"`);
          }
        }
      }
    }
    function hasApplicableType(schTs, kwdT) {
      return schTs.includes(kwdT) || kwdT === "number" && schTs.includes("integer");
    }
    function includesType(ts, t) {
      return ts.includes(t) || t === "integer" && ts.includes("number");
    }
    function narrowSchemaTypes(it, withTypes) {
      const ts = [];
      for (const t of it.dataTypes) {
        if (includesType(withTypes, t))
          ts.push(t);
        else if (withTypes.includes("integer") && t === "number")
          ts.push("integer");
      }
      it.dataTypes = ts;
    }
    function strictTypesError(it, msg) {
      const schemaPath = it.schemaEnv.baseId + it.errSchemaPath;
      msg += ` at "${schemaPath}" (strictTypes)`;
      (0, util_1.checkStrictMode)(it, msg, it.opts.strictTypes);
    }
    var KeywordCxt = class {
      constructor(it, def, keyword) {
        (0, keyword_1.validateKeywordUsage)(it, def, keyword);
        this.gen = it.gen;
        this.allErrors = it.allErrors;
        this.keyword = keyword;
        this.data = it.data;
        this.schema = it.schema[keyword];
        this.$data = def.$data && it.opts.$data && this.schema && this.schema.$data;
        this.schemaValue = (0, util_1.schemaRefOrVal)(it, this.schema, keyword, this.$data);
        this.schemaType = def.schemaType;
        this.parentSchema = it.schema;
        this.params = {};
        this.it = it;
        this.def = def;
        if (this.$data) {
          this.schemaCode = it.gen.const("vSchema", getData(this.$data, it));
        } else {
          this.schemaCode = this.schemaValue;
          if (!(0, keyword_1.validSchemaType)(this.schema, def.schemaType, def.allowUndefined)) {
            throw new Error(`${keyword} value must be ${JSON.stringify(def.schemaType)}`);
          }
        }
        if ("code" in def ? def.trackErrors : def.errors !== false) {
          this.errsCount = it.gen.const("_errs", names_1.default.errors);
        }
      }
      result(condition, successAction, failAction) {
        this.failResult((0, codegen_1.not)(condition), successAction, failAction);
      }
      failResult(condition, successAction, failAction) {
        this.gen.if(condition);
        if (failAction)
          failAction();
        else
          this.error();
        if (successAction) {
          this.gen.else();
          successAction();
          if (this.allErrors)
            this.gen.endIf();
        } else {
          if (this.allErrors)
            this.gen.endIf();
          else
            this.gen.else();
        }
      }
      pass(condition, failAction) {
        this.failResult((0, codegen_1.not)(condition), void 0, failAction);
      }
      fail(condition) {
        if (condition === void 0) {
          this.error();
          if (!this.allErrors)
            this.gen.if(false);
          return;
        }
        this.gen.if(condition);
        this.error();
        if (this.allErrors)
          this.gen.endIf();
        else
          this.gen.else();
      }
      fail$data(condition) {
        if (!this.$data)
          return this.fail(condition);
        const { schemaCode } = this;
        this.fail((0, codegen_1._)`${schemaCode} !== undefined && (${(0, codegen_1.or)(this.invalid$data(), condition)})`);
      }
      error(append, errorParams, errorPaths) {
        if (errorParams) {
          this.setParams(errorParams);
          this._error(append, errorPaths);
          this.setParams({});
          return;
        }
        this._error(append, errorPaths);
      }
      _error(append, errorPaths) {
        ;
        (append ? errors_1.reportExtraError : errors_1.reportError)(this, this.def.error, errorPaths);
      }
      $dataError() {
        (0, errors_1.reportError)(this, this.def.$dataError || errors_1.keyword$DataError);
      }
      reset() {
        if (this.errsCount === void 0)
          throw new Error('add "trackErrors" to keyword definition');
        (0, errors_1.resetErrorsCount)(this.gen, this.errsCount);
      }
      ok(cond) {
        if (!this.allErrors)
          this.gen.if(cond);
      }
      setParams(obj, assign) {
        if (assign)
          Object.assign(this.params, obj);
        else
          this.params = obj;
      }
      block$data(valid, codeBlock, $dataValid = codegen_1.nil) {
        this.gen.block(() => {
          this.check$data(valid, $dataValid);
          codeBlock();
        });
      }
      check$data(valid = codegen_1.nil, $dataValid = codegen_1.nil) {
        if (!this.$data)
          return;
        const { gen, schemaCode, schemaType, def } = this;
        gen.if((0, codegen_1.or)((0, codegen_1._)`${schemaCode} === undefined`, $dataValid));
        if (valid !== codegen_1.nil)
          gen.assign(valid, true);
        if (schemaType.length || def.validateSchema) {
          gen.elseIf(this.invalid$data());
          this.$dataError();
          if (valid !== codegen_1.nil)
            gen.assign(valid, false);
        }
        gen.else();
      }
      invalid$data() {
        const { gen, schemaCode, schemaType, def, it } = this;
        return (0, codegen_1.or)(wrong$DataType(), invalid$DataSchema());
        function wrong$DataType() {
          if (schemaType.length) {
            if (!(schemaCode instanceof codegen_1.Name))
              throw new Error("ajv implementation error");
            const st = Array.isArray(schemaType) ? schemaType : [schemaType];
            return (0, codegen_1._)`${(0, dataType_2.checkDataTypes)(st, schemaCode, it.opts.strictNumbers, dataType_2.DataType.Wrong)}`;
          }
          return codegen_1.nil;
        }
        function invalid$DataSchema() {
          if (def.validateSchema) {
            const validateSchemaRef = gen.scopeValue("validate$data", { ref: def.validateSchema });
            return (0, codegen_1._)`!${validateSchemaRef}(${schemaCode})`;
          }
          return codegen_1.nil;
        }
      }
      subschema(appl, valid) {
        const subschema = (0, subschema_1.getSubschema)(this.it, appl);
        (0, subschema_1.extendSubschemaData)(subschema, this.it, appl);
        (0, subschema_1.extendSubschemaMode)(subschema, appl);
        const nextContext = { ...this.it, ...subschema, items: void 0, props: void 0 };
        subschemaCode(nextContext, valid);
        return nextContext;
      }
      mergeEvaluated(schemaCxt, toName) {
        const { it, gen } = this;
        if (!it.opts.unevaluated)
          return;
        if (it.props !== true && schemaCxt.props !== void 0) {
          it.props = util_1.mergeEvaluated.props(gen, schemaCxt.props, it.props, toName);
        }
        if (it.items !== true && schemaCxt.items !== void 0) {
          it.items = util_1.mergeEvaluated.items(gen, schemaCxt.items, it.items, toName);
        }
      }
      mergeValidEvaluated(schemaCxt, valid) {
        const { it, gen } = this;
        if (it.opts.unevaluated && (it.props !== true || it.items !== true)) {
          gen.if(valid, () => this.mergeEvaluated(schemaCxt, codegen_1.Name));
          return true;
        }
      }
    };
    exports.KeywordCxt = KeywordCxt;
    function keywordCode(it, keyword, def, ruleType) {
      const cxt = new KeywordCxt(it, def, keyword);
      if ("code" in def) {
        def.code(cxt, ruleType);
      } else if (cxt.$data && def.validate) {
        (0, keyword_1.funcKeywordCode)(cxt, def);
      } else if ("macro" in def) {
        (0, keyword_1.macroKeywordCode)(cxt, def);
      } else if (def.compile || def.validate) {
        (0, keyword_1.funcKeywordCode)(cxt, def);
      }
    }
    var JSON_POINTER = /^\/(?:[^~]|~0|~1)*$/;
    var RELATIVE_JSON_POINTER = /^([0-9]+)(#|\/(?:[^~]|~0|~1)*)?$/;
    function getData($data, { dataLevel, dataNames, dataPathArr }) {
      let jsonPointer;
      let data;
      if ($data === "")
        return names_1.default.rootData;
      if ($data[0] === "/") {
        if (!JSON_POINTER.test($data))
          throw new Error(`Invalid JSON-pointer: ${$data}`);
        jsonPointer = $data;
        data = names_1.default.rootData;
      } else {
        const matches = RELATIVE_JSON_POINTER.exec($data);
        if (!matches)
          throw new Error(`Invalid JSON-pointer: ${$data}`);
        const up = +matches[1];
        jsonPointer = matches[2];
        if (jsonPointer === "#") {
          if (up >= dataLevel)
            throw new Error(errorMsg("property/index", up));
          return dataPathArr[dataLevel - up];
        }
        if (up > dataLevel)
          throw new Error(errorMsg("data", up));
        data = dataNames[dataLevel - up];
        if (!jsonPointer)
          return data;
      }
      let expr = data;
      const segments = jsonPointer.split("/");
      for (const segment of segments) {
        if (segment) {
          data = (0, codegen_1._)`${data}${(0, codegen_1.getProperty)((0, util_1.unescapeJsonPointer)(segment))}`;
          expr = (0, codegen_1._)`${expr} && ${data}`;
        }
      }
      return expr;
      function errorMsg(pointerType, up) {
        return `Cannot access ${pointerType} ${up} levels up, current level is ${dataLevel}`;
      }
    }
    exports.getData = getData;
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/runtime/validation_error.js
var require_validation_error = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/runtime/validation_error.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    var ValidationError = class extends Error {
      constructor(errors) {
        super("validation failed");
        this.errors = errors;
        this.ajv = this.validation = true;
      }
    };
    exports.default = ValidationError;
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/compile/ref_error.js
var require_ref_error = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/compile/ref_error.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    var resolve_1 = require_resolve();
    var MissingRefError = class extends Error {
      constructor(resolver, baseId, ref, msg) {
        super(msg || `can't resolve reference ${ref} from id ${baseId}`);
        this.missingRef = (0, resolve_1.resolveUrl)(resolver, baseId, ref);
        this.missingSchema = (0, resolve_1.normalizeId)((0, resolve_1.getFullPath)(resolver, this.missingRef));
      }
    };
    exports.default = MissingRefError;
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/compile/index.js
var require_compile = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/compile/index.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    exports.resolveSchema = exports.getCompilingSchema = exports.resolveRef = exports.compileSchema = exports.SchemaEnv = void 0;
    var codegen_1 = require_codegen();
    var validation_error_1 = require_validation_error();
    var names_1 = require_names();
    var resolve_1 = require_resolve();
    var util_1 = require_util();
    var validate_1 = require_validate();
    var SchemaEnv = class {
      constructor(env) {
        var _a;
        this.refs = {};
        this.dynamicAnchors = {};
        let schema;
        if (typeof env.schema == "object")
          schema = env.schema;
        this.schema = env.schema;
        this.schemaId = env.schemaId;
        this.root = env.root || this;
        this.baseId = (_a = env.baseId) !== null && _a !== void 0 ? _a : (0, resolve_1.normalizeId)(schema === null || schema === void 0 ? void 0 : schema[env.schemaId || "$id"]);
        this.schemaPath = env.schemaPath;
        this.localRefs = env.localRefs;
        this.meta = env.meta;
        this.$async = schema === null || schema === void 0 ? void 0 : schema.$async;
        this.refs = {};
      }
    };
    exports.SchemaEnv = SchemaEnv;
    function compileSchema(sch) {
      const _sch = getCompilingSchema.call(this, sch);
      if (_sch)
        return _sch;
      const rootId = (0, resolve_1.getFullPath)(this.opts.uriResolver, sch.root.baseId);
      const { es5, lines } = this.opts.code;
      const { ownProperties } = this.opts;
      const gen = new codegen_1.CodeGen(this.scope, { es5, lines, ownProperties });
      let _ValidationError;
      if (sch.$async) {
        _ValidationError = gen.scopeValue("Error", {
          ref: validation_error_1.default,
          code: (0, codegen_1._)`require("ajv/dist/runtime/validation_error").default`
        });
      }
      const validateName = gen.scopeName("validate");
      sch.validateName = validateName;
      const schemaCxt = {
        gen,
        allErrors: this.opts.allErrors,
        data: names_1.default.data,
        parentData: names_1.default.parentData,
        parentDataProperty: names_1.default.parentDataProperty,
        dataNames: [names_1.default.data],
        dataPathArr: [codegen_1.nil],
        // TODO can its length be used as dataLevel if nil is removed?
        dataLevel: 0,
        dataTypes: [],
        definedProperties: /* @__PURE__ */ new Set(),
        topSchemaRef: gen.scopeValue("schema", this.opts.code.source === true ? { ref: sch.schema, code: (0, codegen_1.stringify)(sch.schema) } : { ref: sch.schema }),
        validateName,
        ValidationError: _ValidationError,
        schema: sch.schema,
        schemaEnv: sch,
        rootId,
        baseId: sch.baseId || rootId,
        schemaPath: codegen_1.nil,
        errSchemaPath: sch.schemaPath || (this.opts.jtd ? "" : "#"),
        errorPath: (0, codegen_1._)`""`,
        opts: this.opts,
        self: this
      };
      let sourceCode;
      try {
        this._compilations.add(sch);
        (0, validate_1.validateFunctionCode)(schemaCxt);
        gen.optimize(this.opts.code.optimize);
        const validateCode = gen.toString();
        sourceCode = `${gen.scopeRefs(names_1.default.scope)}return ${validateCode}`;
        if (this.opts.code.process)
          sourceCode = this.opts.code.process(sourceCode, sch);
        const makeValidate = new Function(`${names_1.default.self}`, `${names_1.default.scope}`, sourceCode);
        const validate = makeValidate(this, this.scope.get());
        this.scope.value(validateName, { ref: validate });
        validate.errors = null;
        validate.schema = sch.schema;
        validate.schemaEnv = sch;
        if (sch.$async)
          validate.$async = true;
        if (this.opts.code.source === true) {
          validate.source = { validateName, validateCode, scopeValues: gen._values };
        }
        if (this.opts.unevaluated) {
          const { props, items } = schemaCxt;
          validate.evaluated = {
            props: props instanceof codegen_1.Name ? void 0 : props,
            items: items instanceof codegen_1.Name ? void 0 : items,
            dynamicProps: props instanceof codegen_1.Name,
            dynamicItems: items instanceof codegen_1.Name
          };
          if (validate.source)
            validate.source.evaluated = (0, codegen_1.stringify)(validate.evaluated);
        }
        sch.validate = validate;
        return sch;
      } catch (e) {
        delete sch.validate;
        delete sch.validateName;
        if (sourceCode)
          this.logger.error("Error compiling schema, function code:", sourceCode);
        throw e;
      } finally {
        this._compilations.delete(sch);
      }
    }
    exports.compileSchema = compileSchema;
    function resolveRef(root, baseId, ref) {
      var _a;
      ref = (0, resolve_1.resolveUrl)(this.opts.uriResolver, baseId, ref);
      const schOrFunc = root.refs[ref];
      if (schOrFunc)
        return schOrFunc;
      let _sch = resolve2.call(this, root, ref);
      if (_sch === void 0) {
        const schema = (_a = root.localRefs) === null || _a === void 0 ? void 0 : _a[ref];
        const { schemaId } = this.opts;
        if (schema)
          _sch = new SchemaEnv({ schema, schemaId, root, baseId });
      }
      if (_sch === void 0)
        return;
      return root.refs[ref] = inlineOrCompile.call(this, _sch);
    }
    exports.resolveRef = resolveRef;
    function inlineOrCompile(sch) {
      if ((0, resolve_1.inlineRef)(sch.schema, this.opts.inlineRefs))
        return sch.schema;
      return sch.validate ? sch : compileSchema.call(this, sch);
    }
    function getCompilingSchema(schEnv) {
      for (const sch of this._compilations) {
        if (sameSchemaEnv(sch, schEnv))
          return sch;
      }
    }
    exports.getCompilingSchema = getCompilingSchema;
    function sameSchemaEnv(s1, s2) {
      return s1.schema === s2.schema && s1.root === s2.root && s1.baseId === s2.baseId;
    }
    function resolve2(root, ref) {
      let sch;
      while (typeof (sch = this.refs[ref]) == "string")
        ref = sch;
      return sch || this.schemas[ref] || resolveSchema.call(this, root, ref);
    }
    function resolveSchema(root, ref) {
      const p = this.opts.uriResolver.parse(ref);
      const refPath = (0, resolve_1._getFullPath)(this.opts.uriResolver, p);
      let baseId = (0, resolve_1.getFullPath)(this.opts.uriResolver, root.baseId, void 0);
      if (Object.keys(root.schema).length > 0 && refPath === baseId) {
        return getJsonPointer.call(this, p, root);
      }
      const id = (0, resolve_1.normalizeId)(refPath);
      const schOrRef = this.refs[id] || this.schemas[id];
      if (typeof schOrRef == "string") {
        const sch = resolveSchema.call(this, root, schOrRef);
        if (typeof (sch === null || sch === void 0 ? void 0 : sch.schema) !== "object")
          return;
        return getJsonPointer.call(this, p, sch);
      }
      if (typeof (schOrRef === null || schOrRef === void 0 ? void 0 : schOrRef.schema) !== "object")
        return;
      if (!schOrRef.validate)
        compileSchema.call(this, schOrRef);
      if (id === (0, resolve_1.normalizeId)(ref)) {
        const { schema } = schOrRef;
        const { schemaId } = this.opts;
        const schId = schema[schemaId];
        if (schId)
          baseId = (0, resolve_1.resolveUrl)(this.opts.uriResolver, baseId, schId);
        return new SchemaEnv({ schema, schemaId, root, baseId });
      }
      return getJsonPointer.call(this, p, schOrRef);
    }
    exports.resolveSchema = resolveSchema;
    var PREVENT_SCOPE_CHANGE = /* @__PURE__ */ new Set([
      "properties",
      "patternProperties",
      "enum",
      "dependencies",
      "definitions"
    ]);
    function getJsonPointer(parsedRef, { baseId, schema, root }) {
      var _a;
      if (((_a = parsedRef.fragment) === null || _a === void 0 ? void 0 : _a[0]) !== "/")
        return;
      for (const part of parsedRef.fragment.slice(1).split("/")) {
        if (typeof schema === "boolean")
          return;
        const partSchema = schema[(0, util_1.unescapeFragment)(part)];
        if (partSchema === void 0)
          return;
        schema = partSchema;
        const schId = typeof schema === "object" && schema[this.opts.schemaId];
        if (!PREVENT_SCOPE_CHANGE.has(part) && schId) {
          baseId = (0, resolve_1.resolveUrl)(this.opts.uriResolver, baseId, schId);
        }
      }
      let env;
      if (typeof schema != "boolean" && schema.$ref && !(0, util_1.schemaHasRulesButRef)(schema, this.RULES)) {
        const $ref = (0, resolve_1.resolveUrl)(this.opts.uriResolver, baseId, schema.$ref);
        env = resolveSchema.call(this, root, $ref);
      }
      const { schemaId } = this.opts;
      env = env || new SchemaEnv({ schema, schemaId, root, baseId });
      if (env.schema !== env.root.schema)
        return env;
      return void 0;
    }
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/refs/data.json
var require_data = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/refs/data.json"(exports, module) {
    module.exports = {
      $id: "https://raw.githubusercontent.com/ajv-validator/ajv/master/lib/refs/data.json#",
      description: "Meta-schema for $data reference (JSON AnySchema extension proposal)",
      type: "object",
      required: ["$data"],
      properties: {
        $data: {
          type: "string",
          anyOf: [{ format: "relative-json-pointer" }, { format: "json-pointer" }]
        }
      },
      additionalProperties: false
    };
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/fast-uri/lib/utils.js
var require_utils = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/fast-uri/lib/utils.js"(exports, module) {
    "use strict";
    var isUUID = RegExp.prototype.test.bind(/^[\da-f]{8}-[\da-f]{4}-[\da-f]{4}-[\da-f]{4}-[\da-f]{12}$/iu);
    var isIPv4 = RegExp.prototype.test.bind(/^(?:(?:25[0-5]|2[0-4]\d|1\d{2}|[1-9]\d|\d)\.){3}(?:25[0-5]|2[0-4]\d|1\d{2}|[1-9]\d|\d)$/u);
    var isPort = RegExp.prototype.test.bind(/^\d*$/u);
    var isHexPair = RegExp.prototype.test.bind(/^[\da-f]{2}$/iu);
    var isUnreserved = RegExp.prototype.test.bind(/^[\da-z\-._~]$/iu);
    var isPathCharacter = RegExp.prototype.test.bind(/^[A-Za-z0-9\-._~!$&'()*+,;=:@/]$/u);
    var isQueryFragmentCharacter = RegExp.prototype.test.bind(/^[A-Za-z0-9\-._~!$&'()*+,;=:@/?]$/u);
    var isUserinfoCharacter = RegExp.prototype.test.bind(/^[A-Za-z0-9\-._~!$&'()*+,;=:]$/u);
    var BYTE_HEX = new Array(256);
    {
      const HEX_DIGITS = "0123456789ABCDEF";
      for (let i = 0; i < 256; i++) {
        BYTE_HEX[i] = "%" + HEX_DIGITS[i >> 4] + HEX_DIGITS[i & 15];
      }
    }
    function percentEncodeNonAscii(cp) {
      if (cp < 2048) {
        return BYTE_HEX[192 | cp >> 6] + BYTE_HEX[128 | cp & 63];
      }
      if (cp < 65536) {
        return BYTE_HEX[224 | cp >> 12] + BYTE_HEX[128 | cp >> 6 & 63] + BYTE_HEX[128 | cp & 63];
      }
      return BYTE_HEX[240 | cp >> 18] + BYTE_HEX[128 | cp >> 12 & 63] + BYTE_HEX[128 | cp >> 6 & 63] + BYTE_HEX[128 | cp & 63];
    }
    function stringArrayToHexStripped(input) {
      let acc = "";
      let code = 0;
      let i = 0;
      for (i = 0; i < input.length; i++) {
        code = input[i].charCodeAt(0);
        if (code === 48) {
          continue;
        }
        if (!(code >= 48 && code <= 57 || code >= 65 && code <= 70 || code >= 97 && code <= 102)) {
          return "";
        }
        acc += input[i];
        break;
      }
      for (i += 1; i < input.length; i++) {
        code = input[i].charCodeAt(0);
        if (!(code >= 48 && code <= 57 || code >= 65 && code <= 70 || code >= 97 && code <= 102)) {
          return "";
        }
        acc += input[i];
      }
      return acc;
    }
    var isHextet = RegExp.prototype.test.bind(/^[\dA-Fa-f]{1,4}$/);
    var isIPvFuture = RegExp.prototype.test.bind(/^[vV][\dA-Fa-f]+\.[A-Za-z\d\-._~!$&'()*+,;=:]+$/);
    var isZoneCharacter = RegExp.prototype.test.bind(/^[A-Za-z\d\-._~]$/);
    var nonSimpleDomain = RegExp.prototype.test.bind(/[^!"$&'()*+,\-.;=_`a-z{}~]/u);
    function isZoneIdentifier(zone) {
      if (zone.length === 0) return false;
      for (let i = 0; i < zone.length; i++) {
        if (isZoneCharacter(zone[i])) continue;
        if (zone[i] === "%" && i + 2 < zone.length && isHexPair(zone.slice(i + 1, i + 3))) {
          i += 2;
          continue;
        }
        return false;
      }
      return true;
    }
    function compressIPv6ZeroRun(hextets) {
      let bestStart = -1;
      let bestLength = 0;
      let runStart = -1;
      let runLength = 0;
      for (let i = 0; i < hextets.length; i++) {
        if (hextets[i] === "0") {
          if (runStart === -1) runStart = i;
          runLength++;
          if (runLength > bestLength) {
            bestLength = runLength;
            bestStart = runStart;
          }
        } else {
          runStart = -1;
          runLength = 0;
        }
      }
      if (bestLength < 2) return hextets.join(":");
      const head = hextets.slice(0, bestStart).join(":");
      const tail = hextets.slice(bestStart + bestLength).join(":");
      return head + "::" + tail;
    }
    function normalizeIPv6Address(input) {
      const compression = input.indexOf("::");
      if (compression !== -1 && input.indexOf("::", compression + 1) !== -1) return void 0;
      const left = compression === -1 ? input.split(":") : input.slice(0, compression).split(":");
      const right = compression === -1 ? [] : input.slice(compression + 2).split(":");
      if (compression !== -1) {
        if (left.length === 1 && left[0] === "") left.length = 0;
        if (right.length === 1 && right[0] === "") right.length = 0;
      }
      const parts = left.concat(right);
      let hextetCount = 0;
      for (let i = 0; i < parts.length; i++) {
        const part = parts[i];
        if (part === "") return void 0;
        if (part.indexOf(".") !== -1) {
          if (i !== parts.length - 1 || compression !== -1 && right.length === 0 || !isIPv4(part)) return void 0;
          hextetCount += 2;
          continue;
        }
        if (!isHextet(part)) return void 0;
        parts[i] = parseInt(part, 16).toString(16);
        hextetCount++;
      }
      if (compression === -1) {
        if (hextetCount !== 8) return void 0;
        return compressIPv6ZeroRun(parts);
      }
      if (hextetCount >= 8) return void 0;
      const expanded = parts.slice(0, left.length);
      for (let i = hextetCount; i < 8; i++) expanded.push("0");
      for (let i = left.length; i < parts.length; i++) expanded.push(parts[i]);
      return compressIPv6ZeroRun(expanded);
    }
    function normalizeIPv6(host) {
      const bracketed = host[0] === "[" && host[host.length - 1] === "]";
      const hasBracket = host[0] === "[" || host[host.length - 1] === "]";
      if (hasBracket && !bracketed) return { host, isIPV6: false, error: true };
      let input = bracketed ? host.slice(1, -1) : host;
      if (bracketed && isIPvFuture(input)) {
        input = input.toLowerCase();
        return { host: `[${input}]`, escapedHost: input, isIPV6: false, isIPVFuture: true };
      }
      if (findToken(input, ":") < 2) {
        return { host, isIPV6: false, error: bracketed };
      }
      let zoneIdentifier = "";
      const zoneSeparator = input.indexOf("%");
      if (zoneSeparator !== -1) {
        const separatorLength = input.slice(zoneSeparator, zoneSeparator + 3).toLowerCase() === "%25" ? 3 : 1;
        zoneIdentifier = input.slice(zoneSeparator + separatorLength);
        if (!isZoneIdentifier(zoneIdentifier)) return { host, isIPV6: false, error: true };
        input = input.slice(0, zoneSeparator);
      }
      const address = normalizeIPv6Address(input);
      if (address === void 0) return { host, isIPV6: false, error: true };
      return {
        host: address + (zoneIdentifier ? "%" + zoneIdentifier : ""),
        escapedHost: address + (zoneIdentifier ? "%25" + zoneIdentifier : ""),
        isIPV6: true
      };
    }
    function findToken(str, token) {
      let ind = 0;
      for (let i = 0; i < str.length; i++) {
        if (str[i] === token) ind++;
      }
      return ind;
    }
    function removeDotSegments(path) {
      let input = path;
      const output = [];
      let nextSlash = -1;
      let len = 0;
      while (len = input.length) {
        if (len === 1) {
          if (input === ".") {
            break;
          } else if (input === "/") {
            output.push("/");
            break;
          } else {
            output.push(input);
            break;
          }
        } else if (len === 2) {
          if (input[0] === ".") {
            if (input[1] === ".") {
              break;
            } else if (input[1] === "/") {
              input = input.slice(2);
              continue;
            }
          } else if (input[0] === "/") {
            if (input[1] === "." || input[1] === "/") {
              output.push("/");
              break;
            }
          }
        } else if (len === 3) {
          if (input === "/..") {
            if (output.length !== 0) {
              output.pop();
            }
            output.push("/");
            break;
          }
        }
        if (input[0] === ".") {
          if (input[1] === ".") {
            if (input[2] === "/") {
              input = input.slice(3);
              continue;
            }
          } else if (input[1] === "/") {
            input = input.slice(2);
            continue;
          }
        } else if (input[0] === "/") {
          if (input[1] === ".") {
            if (input[2] === "/") {
              input = input.slice(2);
              continue;
            } else if (input[2] === ".") {
              if (input[3] === "/") {
                input = input.slice(3);
                if (output.length !== 0) {
                  output.pop();
                }
                continue;
              }
            }
          }
        }
        if ((nextSlash = input.indexOf("/", 1)) === -1) {
          output.push(input);
          break;
        } else {
          output.push(input.slice(0, nextSlash));
          input = input.slice(nextSlash);
        }
      }
      return output.join("");
    }
    function removeDotSegmentsRelative(path) {
      if (path === "" || path[0] === "/") {
        return removeDotSegments(path);
      }
      const segments = path.split("/");
      const last = segments.length - 1;
      const output = [];
      let trailingDirectory = false;
      for (let i = 0; i <= last; i++) {
        const segment = segments[i];
        if (segment === "." || segment === "..") {
          if (segment === "..") {
            if (output.length !== 0 && output[output.length - 1] !== "..") {
              output.pop();
            } else {
              output.push("..");
            }
          }
          trailingDirectory = i === last;
        } else {
          output.push(segment);
        }
      }
      if (trailingDirectory && output[output.length - 1] !== "..") {
        output.push("");
      }
      if (output.length === 0 || output[0] === "" || output[0].includes(":")) {
        output.unshift(".");
      }
      return output.join("/");
    }
    var HOST_DELIMS = { "@": "%40", "/": "%2F", "?": "%3F", "#": "%23", ":": "%3A" };
    var HOST_DELIM_RE = /[@/?#:]/g;
    var HOST_DELIM_NO_COLON_RE = /[@/?#]/g;
    function reescapeHostDelimiters(host, isIP) {
      const re = isIP ? HOST_DELIM_NO_COLON_RE : HOST_DELIM_RE;
      re.lastIndex = 0;
      return host.replace(re, (ch) => HOST_DELIMS[ch]);
    }
    function normalizePercentEncoding(input, decodeUnreserved = false) {
      if (input.indexOf("%") === -1) {
        return input;
      }
      let output = "";
      for (let i = 0; i < input.length; i++) {
        if (input[i] === "%" && i + 2 < input.length) {
          const hex = input.slice(i + 1, i + 3);
          if (isHexPair(hex)) {
            const normalizedHex = hex.toUpperCase();
            const decoded = String.fromCharCode(parseInt(normalizedHex, 16));
            if (decodeUnreserved && isUnreserved(decoded)) {
              output += decoded;
            } else {
              output += "%" + normalizedHex;
            }
            i += 2;
            continue;
          }
        }
        output += input[i];
      }
      return output;
    }
    function normalizePathEncoding(input) {
      let output = "";
      for (let i = 0; i < input.length; i++) {
        const ch = input[i];
        if (ch === "%" && i + 2 < input.length) {
          const hex = input.slice(i + 1, i + 3);
          if (isHexPair(hex)) {
            const normalizedHex = hex.toUpperCase();
            const decoded = String.fromCharCode(parseInt(normalizedHex, 16));
            if (decoded !== "." && isUnreserved(decoded)) {
              output += decoded;
            } else {
              output += "%" + normalizedHex;
            }
            i += 2;
            continue;
          }
        }
        if (isPathCharacter(ch)) {
          output += ch;
        } else {
          const code = input.charCodeAt(i);
          if (code < 128) {
            output += isEscapeSafe(code) ? ch : BYTE_HEX[code];
          } else if (code < 55296 || code > 57343) {
            output += percentEncodeNonAscii(code);
          } else if (code <= 56319 && i + 1 < input.length) {
            const low = input.charCodeAt(i + 1);
            if (low >= 56320 && low <= 57343) {
              output += percentEncodeNonAscii(65536 + (code - 55296 << 10) + (low - 56320));
              i++;
            } else {
              output += percentEncodeNonAscii(65533);
            }
          } else {
            output += percentEncodeNonAscii(65533);
          }
        }
      }
      return output;
    }
    function serializePathEncoding(input, pathNoScheme = false) {
      let output = "";
      let firstSegment = pathNoScheme && input[0] !== "/";
      for (let i = 0; i < input.length; i++) {
        const ch = input[i];
        if (ch === "%" && i + 2 < input.length) {
          const hex = input.slice(i + 1, i + 3);
          if (isHexPair(hex)) {
            output += "%" + hex.toUpperCase();
            i += 2;
            continue;
          }
        }
        if (ch === "/") {
          firstSegment = false;
        }
        if (isPathCharacter(ch) && (ch !== ":" || !firstSegment)) {
          output += ch;
        } else {
          const code = input.charCodeAt(i);
          if (code < 128) {
            output += BYTE_HEX[code];
          } else if (code < 55296 || code > 57343) {
            output += percentEncodeNonAscii(code);
          } else if (code <= 56319 && i + 1 < input.length) {
            const low = input.charCodeAt(i + 1);
            if (low >= 56320 && low <= 57343) {
              output += percentEncodeNonAscii(65536 + (code - 55296 << 10) + (low - 56320));
              i++;
            } else {
              output += percentEncodeNonAscii(65533);
            }
          } else {
            output += percentEncodeNonAscii(65533);
          }
        }
      }
      return output;
    }
    function encodeComponent(input, isAllowed) {
      let output = "";
      for (let i = 0; i < input.length; i++) {
        const ch = input[i];
        if (ch === "%" && i + 2 < input.length) {
          const hex = input.slice(i + 1, i + 3);
          if (isHexPair(hex)) {
            output += "%" + hex.toUpperCase();
            i += 2;
            continue;
          }
        }
        if (isAllowed(ch)) {
          output += ch;
        } else {
          const code = input.charCodeAt(i);
          if (code < 128) {
            output += BYTE_HEX[code];
          } else if (code < 55296 || code > 57343) {
            output += percentEncodeNonAscii(code);
          } else if (code <= 56319 && i + 1 < input.length) {
            const low = input.charCodeAt(i + 1);
            if (low >= 56320 && low <= 57343) {
              output += percentEncodeNonAscii(65536 + (code - 55296 << 10) + (low - 56320));
              i++;
            } else {
              output += percentEncodeNonAscii(65533);
            }
          } else {
            output += percentEncodeNonAscii(65533);
          }
        }
      }
      return output;
    }
    function encodeUserinfo(input) {
      return encodeComponent(input, isUserinfoCharacter);
    }
    function encodeQuery(input) {
      return encodeComponent(input, isQueryFragmentCharacter);
    }
    function encodeFragment(input) {
      return encodeComponent(input, isQueryFragmentCharacter);
    }
    function isEscapeSafe(cp) {
      return cp >= 48 && cp <= 57 || cp >= 65 && cp <= 90 || cp >= 97 && cp <= 122 || cp === 42 || cp === 43 || cp === 45 || cp === 46 || cp === 47 || cp === 64 || cp === 95;
    }
    function normalizeQueryFragmentEncoding(input) {
      let output = "";
      for (let i = 0; i < input.length; i++) {
        const ch = input[i];
        if (ch === "%" && i + 2 < input.length) {
          const hex = input.slice(i + 1, i + 3);
          if (isHexPair(hex)) {
            const normalizedHex = hex.toUpperCase();
            const decoded = String.fromCharCode(parseInt(normalizedHex, 16));
            if (isUnreserved(decoded)) {
              output += decoded;
            } else {
              output += "%" + normalizedHex;
            }
            i += 2;
            continue;
          }
        }
        if (isQueryFragmentCharacter(ch)) {
          output += ch;
        } else {
          const code = input.charCodeAt(i);
          if (code < 128) {
            output += isEscapeSafe(code) ? ch : BYTE_HEX[code];
          } else if (code < 55296 || code > 57343) {
            output += percentEncodeNonAscii(code);
          } else if (code <= 56319 && i + 1 < input.length) {
            const low = input.charCodeAt(i + 1);
            if (low >= 56320 && low <= 57343) {
              output += percentEncodeNonAscii(65536 + (code - 55296 << 10) + (low - 56320));
              i++;
            } else {
              output += percentEncodeNonAscii(65533);
            }
          } else {
            output += percentEncodeNonAscii(65533);
          }
        }
      }
      return output;
    }
    function escapePreservingEscapes(input) {
      let output = "";
      for (let i = 0; i < input.length; i++) {
        if (input[i] === "%" && i + 2 < input.length) {
          const hex = input.slice(i + 1, i + 3);
          if (isHexPair(hex)) {
            output += "%" + hex.toUpperCase();
            i += 2;
            continue;
          }
        }
        output += escape(input[i]);
      }
      return output;
    }
    function recomposeAuthority(component) {
      const uriTokens = [];
      if (component.userinfo !== void 0) {
        uriTokens.push(encodeUserinfo(component.userinfo));
        uriTokens.push("@");
      }
      if (component.host !== void 0) {
        let host = component.host;
        if (!isIPv4(host)) {
          let ipV6res = normalizeIPv6(host);
          if (ipV6res.isIPV6 !== true && ipV6res.isIPVFuture !== true) {
            host = normalizePercentEncoding(host, true);
            ipV6res = normalizeIPv6(host);
          }
          if (ipV6res.isIPV6 === true || ipV6res.isIPVFuture === true) {
            host = `[${ipV6res.escapedHost}]`;
          } else {
            host = reescapeHostDelimiters(host, false);
          }
        }
        uriTokens.push(host);
      }
      if (typeof component.port === "number" || typeof component.port === "string") {
        const port = String(component.port);
        if (!isPort(port)) {
          throw new TypeError("URI port is malformed.");
        }
        uriTokens.push(":");
        uriTokens.push(port);
      }
      return uriTokens.length ? uriTokens.join("") : void 0;
    }
    module.exports = {
      nonSimpleDomain,
      recomposeAuthority,
      reescapeHostDelimiters,
      normalizePercentEncoding,
      normalizePathEncoding,
      serializePathEncoding,
      normalizeQueryFragmentEncoding,
      encodeUserinfo,
      encodeQuery,
      encodeFragment,
      escapePreservingEscapes,
      removeDotSegments,
      removeDotSegmentsRelative,
      isIPv4,
      isUUID,
      normalizeIPv6,
      stringArrayToHexStripped
    };
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/fast-uri/lib/schemes.js
var require_schemes = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/fast-uri/lib/schemes.js"(exports, module) {
    "use strict";
    var { isUUID } = require_utils();
    var URN_REG = /^([\da-z][\d\-a-z]{0,31}):((?:[\w!$'()*+,\-./:;=@]|%[\da-f]{2})+)$/iu;
    var supportedSchemeNames = (
      /** @type {const} */
      [
        "http",
        "https",
        "ws",
        "wss",
        "urn",
        "urn:uuid"
      ]
    );
    function isValidSchemeName(name) {
      return supportedSchemeNames.indexOf(
        /** @type {*} */
        name
      ) !== -1;
    }
    function wsIsSecure(wsComponent) {
      if (wsComponent.secure === true) {
        return true;
      } else if (wsComponent.secure === false) {
        return false;
      } else if (wsComponent.scheme) {
        return wsComponent.scheme.length === 3 && (wsComponent.scheme[0] === "w" || wsComponent.scheme[0] === "W") && (wsComponent.scheme[1] === "s" || wsComponent.scheme[1] === "S") && (wsComponent.scheme[2] === "s" || wsComponent.scheme[2] === "S");
      } else {
        return false;
      }
    }
    function httpParse(component) {
      if (!component.host) {
        component.error = component.error || "HTTP URIs must have a host.";
      }
      return component;
    }
    function httpSerialize(component) {
      const secure = String(component.scheme).toLowerCase() === "https";
      if (component.port === (secure ? 443 : 80) || component.port === "") {
        component.port = void 0;
      }
      if (!component.path) {
        component.path = "/";
      }
      return component;
    }
    function wsParse(wsComponent) {
      wsComponent.secure = wsIsSecure(wsComponent);
      wsComponent.resourceName = (wsComponent.path || "/") + (wsComponent.query ? "?" + wsComponent.query : "");
      wsComponent.path = void 0;
      wsComponent.query = void 0;
      return wsComponent;
    }
    function wsSerialize(wsComponent) {
      if (wsComponent.port === (wsIsSecure(wsComponent) ? 443 : 80) || wsComponent.port === "") {
        wsComponent.port = void 0;
      }
      if (typeof wsComponent.secure === "boolean") {
        wsComponent.scheme = wsComponent.secure ? "wss" : "ws";
        wsComponent.secure = void 0;
      }
      if (wsComponent.resourceName) {
        const queryIndex = wsComponent.resourceName.indexOf("?");
        const path = queryIndex === -1 ? wsComponent.resourceName : wsComponent.resourceName.slice(0, queryIndex);
        wsComponent.path = path && path !== "/" ? path : void 0;
        wsComponent.query = queryIndex === -1 ? void 0 : wsComponent.resourceName.slice(queryIndex + 1);
        wsComponent.resourceName = void 0;
      }
      wsComponent.fragment = void 0;
      return wsComponent;
    }
    function urnParse(urnComponent, options) {
      if (!urnComponent.path) {
        urnComponent.error = "URN can not be parsed";
        return urnComponent;
      }
      const matches = urnComponent.path.match(URN_REG);
      if (matches && matches[0] === urnComponent.path) {
        const scheme = options.scheme || urnComponent.scheme || "urn";
        urnComponent.nid = matches[1].toLowerCase();
        urnComponent.nss = matches[2];
        const urnScheme = `${scheme}:${options.nid || urnComponent.nid}`;
        const schemeHandler = getSchemeHandler(urnScheme);
        urnComponent.path = void 0;
        if (schemeHandler) {
          urnComponent = schemeHandler.parse(urnComponent, options);
        }
      } else {
        urnComponent.error = urnComponent.error || "URN can not be parsed.";
      }
      return urnComponent;
    }
    function urnSerialize(urnComponent, options) {
      if (urnComponent.nid === void 0) {
        throw new Error("URN without nid cannot be serialized");
      }
      const scheme = options.scheme || urnComponent.scheme || "urn";
      const nid = urnComponent.nid.toLowerCase();
      const urnScheme = `${scheme}:${options.nid || nid}`;
      const schemeHandler = getSchemeHandler(urnScheme);
      if (schemeHandler) {
        urnComponent = schemeHandler.serialize(urnComponent, options);
      }
      const uriComponent = urnComponent;
      const nss = urnComponent.nss;
      uriComponent.path = `${nid || options.nid}:${nss}`;
      options.skipEscape = true;
      return uriComponent;
    }
    function urnuuidParse(urnComponent, options) {
      const uuidComponent = urnComponent;
      uuidComponent.uuid = uuidComponent.nss;
      uuidComponent.nss = void 0;
      if (!options.tolerant && (!uuidComponent.uuid || !isUUID(uuidComponent.uuid))) {
        uuidComponent.error = uuidComponent.error || "UUID is not valid.";
      }
      return uuidComponent;
    }
    function urnuuidSerialize(uuidComponent) {
      const urnComponent = uuidComponent;
      urnComponent.nss = (uuidComponent.uuid || "").toLowerCase();
      return urnComponent;
    }
    var http = (
      /** @type {SchemeHandler} */
      {
        scheme: "http",
        domainHost: true,
        parse: httpParse,
        serialize: httpSerialize
      }
    );
    var https = (
      /** @type {SchemeHandler} */
      {
        scheme: "https",
        domainHost: http.domainHost,
        parse: httpParse,
        serialize: httpSerialize
      }
    );
    var ws = (
      /** @type {SchemeHandler} */
      {
        scheme: "ws",
        domainHost: true,
        parse: wsParse,
        serialize: wsSerialize
      }
    );
    var wss = (
      /** @type {SchemeHandler} */
      {
        scheme: "wss",
        domainHost: ws.domainHost,
        parse: ws.parse,
        serialize: ws.serialize
      }
    );
    var urn = (
      /** @type {SchemeHandler} */
      {
        scheme: "urn",
        parse: urnParse,
        serialize: urnSerialize,
        skipNormalize: true
      }
    );
    var urnuuid = (
      /** @type {SchemeHandler} */
      {
        scheme: "urn:uuid",
        parse: urnuuidParse,
        serialize: urnuuidSerialize,
        skipNormalize: true
      }
    );
    var SCHEMES = (
      /** @type {Record<SchemeName, SchemeHandler>} */
      {
        http,
        https,
        ws,
        wss,
        urn,
        "urn:uuid": urnuuid
      }
    );
    Object.setPrototypeOf(SCHEMES, null);
    function getSchemeHandler(scheme) {
      return scheme && (SCHEMES[
        /** @type {SchemeName} */
        scheme
      ] || SCHEMES[
        /** @type {SchemeName} */
        scheme.toLowerCase()
      ]) || void 0;
    }
    module.exports = {
      wsIsSecure,
      SCHEMES,
      isValidSchemeName,
      getSchemeHandler
    };
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/fast-uri/index.js
var require_fast_uri = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/fast-uri/index.js"(exports, module) {
    "use strict";
    var { normalizeIPv6, removeDotSegments, removeDotSegmentsRelative, recomposeAuthority, normalizePercentEncoding, normalizePathEncoding, serializePathEncoding, normalizeQueryFragmentEncoding, encodeQuery, encodeFragment, reescapeHostDelimiters, isIPv4, nonSimpleDomain } = require_utils();
    var { SCHEMES, getSchemeHandler } = require_schemes();
    var VALID_SCHEME = /^[A-Za-z][A-Za-z0-9+.-]*$/u;
    var MALFORMED_SCHEME_ERROR = "URI scheme is malformed.";
    var MALFORMED_HOST_ERROR = "URI host is malformed.";
    var FORBIDDEN_DOMAIN_HOST_CHARACTER = /[\0-\x20"#/:<>?@[\\\]^`{|}\x7F]/u;
    function validateScheme(scheme) {
      const stringScheme = String(scheme);
      if (!VALID_SCHEME.test(stringScheme)) {
        throw new TypeError(MALFORMED_SCHEME_ERROR);
      }
      return stringScheme;
    }
    function normalize(uri, options) {
      if (typeof uri === "string") {
        uri = /** @type {T} */
        normalizeString(uri, options);
      } else if (typeof uri === "object") {
        uri = /** @type {T} */
        parse(serialize(uri, options), options);
      }
      return uri;
    }
    function resolve2(baseURI, relativeURI, options) {
      const schemelessOptions = options ? Object.assign({ scheme: "null" }, options) : { scheme: "null" };
      const {
        parsed: baseParsed,
        malformedAuthorityOrPort: baseMalformed,
        malformedPercentEncoding: baseMalformedPercentEncoding,
        malformedSchemeSpecific: baseMalformedSchemeSpecific,
        malformedHost: baseMalformedHost,
        malformedScheme: baseMalformedScheme
      } = parseWithStatus(baseURI, schemelessOptions);
      const {
        parsed: relativeParsed,
        malformedAuthorityOrPort: relativeMalformed,
        malformedPercentEncoding: relativeMalformedPercentEncoding,
        malformedSchemeSpecific: relativeMalformedSchemeSpecific,
        malformedHost: relativeMalformedHost,
        malformedScheme: relativeMalformedScheme
      } = parseWithStatus(relativeURI, schemelessOptions);
      if (baseMalformed || relativeMalformed || baseMalformedPercentEncoding || relativeMalformedPercentEncoding || baseMalformedSchemeSpecific || relativeMalformedSchemeSpecific || baseMalformedHost || relativeMalformedHost || baseMalformedScheme || relativeMalformedScheme) {
        throw new Error(baseParsed.error || relativeParsed.error || "URI is malformed.");
      }
      const resolved = resolveComponent(baseParsed, relativeParsed, schemelessOptions, true);
      const resolvedSchemeHandler = getSchemeHandler(options && options.scheme || resolved.scheme);
      const resolvedHost = resolved.host;
      const resolvedHostIsIP = resolvedHost !== void 0 && resolvedHost !== "" && (isIPv4(resolvedHost) || normalizeIPv6(resolvedHost).isIPV6);
      if (hasForbiddenDomainHost(resolved, options || {}, resolvedSchemeHandler, resolvedHostIsIP)) {
        throw new Error(MALFORMED_HOST_ERROR);
      }
      canonicalizeHost(resolved, options || {}, resolvedSchemeHandler, resolvedHostIsIP);
      const encodedASCIIHost = resolvedHost && resolvedHost.indexOf("%") !== -1 && !new RegExp("\\P{ASCII}", "u").test(resolvedHost);
      if (resolved.error && !encodedASCIIHost) {
        throw new Error(resolved.error);
      }
      schemelessOptions.skipEscape = true;
      return serialize(resolved, schemelessOptions);
    }
    function resolveComponent(base, relative, options, skipNormalization) {
      const target = {};
      if (!skipNormalization) {
        base = parse(serialize(base, options), options);
        relative = parse(serialize(relative, options), options);
      }
      options = options || {};
      if (!options.tolerant && relative.scheme) {
        target.scheme = relative.scheme;
        target.userinfo = relative.userinfo;
        target.host = relative.host;
        target.port = relative.port;
        target.path = removeDotSegments(relative.path || "");
        target.query = relative.query;
      } else {
        if (relative.userinfo !== void 0 || relative.host !== void 0 || relative.port !== void 0) {
          target.userinfo = relative.userinfo;
          target.host = relative.host;
          target.port = relative.port;
          target.path = removeDotSegments(relative.path || "");
          target.query = relative.query;
        } else {
          if (!relative.path) {
            target.path = base.path;
            if (relative.query !== void 0) {
              target.query = relative.query;
            } else {
              target.query = base.query;
            }
          } else {
            if (relative.path[0] === "/") {
              target.path = removeDotSegments(relative.path);
            } else {
              const baseHasAuthority = base.userinfo !== void 0 || base.host !== void 0 || base.port !== void 0;
              if (baseHasAuthority && !base.path) {
                target.path = "/" + relative.path;
              } else if (!base.path) {
                target.path = relative.path;
              } else {
                target.path = base.path.slice(0, base.path.lastIndexOf("/") + 1) + relative.path;
              }
              target.path = base.scheme === void 0 && !baseHasAuthority && target.path[0] !== "/" ? removeDotSegmentsRelative(target.path) : removeDotSegments(target.path);
            }
            target.query = relative.query;
          }
          target.userinfo = base.userinfo;
          target.host = base.host;
          target.port = base.port;
        }
        target.scheme = base.scheme;
      }
      target.fragment = relative.fragment;
      return target;
    }
    function equal(uriA, uriB, options) {
      const normalizedA = normalizeComparableURI(uriA, options);
      const normalizedB = normalizeComparableURI(uriB, options);
      return normalizedA !== void 0 && normalizedB !== void 0 && normalizedA === normalizedB;
    }
    function serialize(cmpts, opts) {
      const component = {
        host: cmpts.host,
        scheme: cmpts.scheme,
        userinfo: cmpts.userinfo,
        port: cmpts.port,
        path: cmpts.path,
        query: cmpts.query,
        nid: cmpts.nid,
        nss: cmpts.nss,
        uuid: cmpts.uuid,
        fragment: cmpts.fragment,
        reference: cmpts.reference,
        resourceName: cmpts.resourceName,
        secure: cmpts.secure,
        error: ""
      };
      const options = Object.assign({}, opts);
      const uriTokens = [];
      if (component.scheme) {
        component.scheme = validateScheme(component.scheme);
      }
      const schemeHandler = getSchemeHandler(options.scheme || component.scheme);
      if (schemeHandler && schemeHandler.serialize) schemeHandler.serialize(component, options);
      const hasAuthority = component.userinfo !== void 0 || component.host !== void 0 || component.port !== void 0;
      const schemelessReference = (component.scheme === void 0 || options.reference === "suffix") && !hasAuthority;
      const pathNoScheme = !options.skipEscape && schemelessReference;
      if (component.path !== void 0) {
        if (!options.skipEscape) {
          component.path = serializePathEncoding(component.path, pathNoScheme);
        } else {
          component.path = normalizePercentEncoding(component.path);
        }
      }
      if (options.reference !== "suffix" && component.scheme) {
        component.scheme = validateScheme(component.scheme);
        uriTokens.push(component.scheme, ":");
      }
      const authority = recomposeAuthority(component);
      if (authority !== void 0) {
        if (options.reference !== "suffix") {
          uriTokens.push("//");
        }
        uriTokens.push(authority);
        if (component.path && component.path[0] !== "/") {
          uriTokens.push("/");
        }
      }
      if (component.path !== void 0) {
        let s = component.path;
        if (!options.absolutePath && (!schemeHandler || !schemeHandler.absolutePath)) {
          s = schemelessReference && s[0] !== "/" ? removeDotSegmentsRelative(s) : removeDotSegments(s);
        }
        if (schemelessReference) {
          s = serializePathEncoding(s, true);
        }
        if (authority === void 0 && s[0] === "/" && s[1] === "/") {
          s = "/%2F" + s.slice(2);
        }
        uriTokens.push(s);
      }
      if (component.query !== void 0) {
        uriTokens.push("?", encodeQuery(component.query));
      }
      if (component.fragment !== void 0) {
        uriTokens.push("#", encodeFragment(component.fragment));
      }
      return uriTokens.join("");
    }
    var URI_PARSE = /^(?:([^#/:?]+):)?(?:\/\/((?:([^#/?@]*)@)?(\[[^#/?\]]+\]|[^#/:?]*)(?::(\d*))?))?([^#?]*)(?:\?([^#]*))?(?:#((?:.|[\n\r])*))?/u;
    var AUTHORITY_PREFIX = /^(?:[^#/:?]+:)?\/\/([^/?#]*)/;
    var AUTHORITY_INTRODUCER_REGION = /^(?:[^#/:?]+:)?([/\\\t\n\r]*)/;
    function getParseError(parsed, matches) {
      if (matches[2] !== void 0 && parsed.path && parsed.path[0] !== "/") {
        return 'URI path must start with "/" when authority is present.';
      }
      if (typeof parsed.port === "number" && (parsed.port < 0 || parsed.port > 65535)) {
        return "URI port is malformed.";
      }
      return void 0;
    }
    function hasMalformedPercentEncoding(component) {
      if (component === void 0) return false;
      let percent = component.indexOf("%");
      while (percent !== -1) {
        if (percent + 2 >= component.length || !/^[\da-f]{2}$/iu.test(component.slice(percent + 1, percent + 3))) {
          return true;
        }
        percent = component.indexOf("%", percent + 3);
      }
      return false;
    }
    function isIPLiteral(host) {
      return host[0] === "[" && host[host.length - 1] === "]";
    }
    function hasMalformedComponentPercentEncoding(matches) {
      const host = matches[4];
      return hasMalformedPercentEncoding(matches[3]) || host !== void 0 && !isIPLiteral(host) && hasMalformedPercentEncoding(host) || hasMalformedPercentEncoding(matches[6]) || hasMalformedPercentEncoding(matches[7]) || hasMalformedPercentEncoding(matches[8]);
    }
    function canonicalizeHost(parsed, options, schemeHandler, isIP) {
      if (hasForbiddenDomainHost(parsed, options, schemeHandler, isIP)) {
        parsed.error = parsed.error || MALFORMED_HOST_ERROR;
        return true;
      }
      if (!options.unicodeSupport && (!schemeHandler || !schemeHandler.unicodeSupport) && parsed.host && !isIPLiteral(parsed.host) && (options.domainHost || schemeHandler && schemeHandler.domainHost) && isIP === false && nonSimpleDomain(parsed.host)) {
        let url;
        try {
          url = new URL("http://" + parsed.host);
        } catch (e) {
          parsed.error = parsed.error || "Host's domain name can not be converted to ASCII: " + e;
          return true;
        }
        if (!isHostOnlyURL(url)) {
          parsed.error = parsed.error || MALFORMED_HOST_ERROR;
          return true;
        }
        parsed.host = url.hostname;
      }
      return false;
    }
    function hasForbiddenDomainHost(parsed, options, schemeHandler, isIP) {
      return Boolean(
        parsed.host && isIP === false && !isIPLiteral(parsed.host) && (options.domainHost || schemeHandler && schemeHandler.domainHost) && FORBIDDEN_DOMAIN_HOST_CHARACTER.test(parsed.host)
      );
    }
    function isHostOnlyURL(url) {
      return url.username === "" && url.password === "" && url.port === "" && url.pathname === "/" && url.search === "" && url.hash === "" && url.hostname !== "";
    }
    function parseWithStatus(uri, opts) {
      const options = Object.assign({}, opts);
      const parsed = {
        scheme: void 0,
        userinfo: void 0,
        host: "",
        port: void 0,
        path: "",
        query: void 0,
        fragment: void 0
      };
      let malformedAuthorityOrPort = false;
      let malformedPercentEncoding = false;
      let malformedSchemeSpecific = false;
      let malformedHost = false;
      let malformedIPLiteral = false;
      let malformedScheme = false;
      let isIP = false;
      if (options.reference === "suffix") {
        if (options.scheme) {
          uri = options.scheme + ":" + uri;
        } else {
          uri = "//" + uri;
        }
      }
      const authorityMatch = uri.match(AUTHORITY_PREFIX);
      if (authorityMatch !== null && authorityMatch[1].indexOf("\\") !== -1) {
        parsed.error = "URI authority must not contain a literal backslash.";
        malformedAuthorityOrPort = true;
      }
      const introducerMatch = uri.match(AUTHORITY_INTRODUCER_REGION);
      if (introducerMatch !== null) {
        const region = introducerMatch[1];
        const normalizedRegion = region.replace(/[\t\n\r]/g, "");
        if (normalizedRegion.length >= 2) {
          if (normalizedRegion.slice(0, 2) !== "//") {
            parsed.error = parsed.error || "URI authority must not contain a literal backslash.";
            malformedAuthorityOrPort = true;
          } else if (region.length !== normalizedRegion.length) {
            parsed.error = parsed.error || "URI authority introducer must not contain whitespace.";
            malformedAuthorityOrPort = true;
          }
        }
      }
      const matches = uri.match(URI_PARSE);
      if (matches) {
        parsed.scheme = matches[1];
        parsed.userinfo = matches[3];
        parsed.host = matches[4];
        parsed.port = parseInt(matches[5], 10);
        parsed.path = matches[6] || "";
        parsed.query = matches[7];
        parsed.fragment = matches[8];
        if (parsed.scheme !== void 0) {
          if (VALID_SCHEME.test(parsed.scheme)) {
            parsed.scheme = parsed.scheme.toLowerCase();
          } else {
            parsed.error = parsed.error || MALFORMED_SCHEME_ERROR;
            malformedScheme = true;
          }
        }
        malformedPercentEncoding = hasMalformedComponentPercentEncoding(matches);
        if (malformedPercentEncoding) {
          parsed.error = parsed.error || "URI contains malformed percent-encoding.";
        }
        if (isNaN(parsed.port)) {
          parsed.port = matches[5];
        }
        const parseError = getParseError(parsed, matches);
        if (parseError !== void 0) {
          parsed.error = parsed.error || parseError;
          malformedAuthorityOrPort = true;
        }
        if (parsed.host) {
          const ipv4result = isIPv4(parsed.host);
          if (ipv4result === false) {
            const bracketedIPLiteral = isIPLiteral(parsed.host);
            const hasIPLiteralBracket = parsed.host.indexOf("[") !== -1 || parsed.host.indexOf("]") !== -1;
            const ipv6result = normalizeIPv6(parsed.host);
            isIP = ipv6result.isIPV6 || ipv6result.isIPVFuture === true;
            malformedIPLiteral = hasIPLiteralBracket && (!bracketedIPLiteral || ipv6result.error === true);
            parsed.host = isIP ? ipv6result.host : ipv6result.host.toLowerCase();
            if (malformedIPLiteral) {
              parsed.error = parsed.error || MALFORMED_HOST_ERROR;
              malformedAuthorityOrPort = true;
            }
          } else {
            isIP = true;
          }
        }
        if (parsed.scheme === void 0 && parsed.userinfo === void 0 && parsed.host === void 0 && parsed.port === void 0 && parsed.query === void 0 && !parsed.path) {
          parsed.reference = "same-document";
        } else if (parsed.scheme === void 0) {
          parsed.reference = "relative";
        } else if (parsed.fragment === void 0) {
          parsed.reference = "absolute";
        } else {
          parsed.reference = "uri";
        }
        if (options.reference && options.reference !== "suffix" && options.reference !== parsed.reference) {
          parsed.error = parsed.error || "URI is not a " + options.reference + " reference.";
        }
        const schemeHandler = getSchemeHandler(options.scheme || parsed.scheme);
        if (!malformedIPLiteral) {
          malformedHost = canonicalizeHost(parsed, options, schemeHandler, isIP);
        }
        if (uri.indexOf("%") !== -1 && parsed.host !== void 0 && !malformedIPLiteral) {
          let host = isIP ? parsed.host : normalizePercentEncoding(parsed.host, true);
          if (!isIP) {
            host = normalizePercentEncoding(host.toLowerCase());
          }
          parsed.host = isIP || options.scheme !== "null" ? reescapeHostDelimiters(host, isIP) : host;
        }
        if (!schemeHandler || schemeHandler && !schemeHandler.skipNormalize) {
          if (parsed.path) {
            parsed.path = normalizePathEncoding(parsed.path);
          }
          if (parsed.query) {
            parsed.query = normalizeQueryFragmentEncoding(parsed.query);
          }
          if (parsed.fragment) {
            parsed.fragment = normalizeQueryFragmentEncoding(parsed.fragment);
          }
        }
        if (schemeHandler && schemeHandler.parse) {
          schemeHandler.parse(parsed, options);
          if (schemeHandler === SCHEMES.urn && parsed.nid === void 0) {
            malformedSchemeSpecific = true;
          }
        }
      } else {
        parsed.error = parsed.error || "URI can not be parsed.";
      }
      return { parsed, malformedAuthorityOrPort, malformedPercentEncoding, malformedSchemeSpecific, malformedHost, malformedScheme };
    }
    function parse(uri, opts) {
      return parseWithStatus(uri, opts).parsed;
    }
    function normalizeString(uri, opts) {
      return normalizeStringWithStatus(uri, opts).normalized;
    }
    function normalizeStringWithStatus(uri, opts) {
      const { parsed, malformedAuthorityOrPort, malformedPercentEncoding, malformedSchemeSpecific, malformedHost, malformedScheme } = parseWithStatus(uri, opts);
      return {
        normalized: malformedAuthorityOrPort || malformedPercentEncoding || malformedSchemeSpecific || malformedHost || malformedScheme ? uri : serialize(parsed, opts),
        malformedAuthorityOrPort,
        malformedPercentEncoding,
        malformedSchemeSpecific,
        malformedHost,
        malformedScheme
      };
    }
    function normalizeComparableURI(uri, opts) {
      if (typeof uri !== "string" && typeof uri !== "object") {
        return void 0;
      }
      let value;
      try {
        value = typeof uri === "string" ? uri : serialize(uri, opts);
      } catch {
        return void 0;
      }
      const { normalized, malformedAuthorityOrPort, malformedPercentEncoding, malformedSchemeSpecific, malformedHost, malformedScheme } = normalizeStringWithStatus(value, opts);
      return malformedAuthorityOrPort || malformedPercentEncoding || malformedSchemeSpecific || malformedHost || malformedScheme ? void 0 : normalized;
    }
    var fastUri = {
      SCHEMES,
      normalize,
      resolve: resolve2,
      resolveComponent,
      equal,
      serialize,
      parse
    };
    module.exports = fastUri;
    module.exports.default = fastUri;
    module.exports.fastUri = fastUri;
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/runtime/uri.js
var require_uri = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/runtime/uri.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    var uri = require_fast_uri();
    uri.code = 'require("ajv/dist/runtime/uri").default';
    exports.default = uri;
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/core.js
var require_core = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/core.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    exports.CodeGen = exports.Name = exports.nil = exports.stringify = exports.str = exports._ = exports.KeywordCxt = void 0;
    var validate_1 = require_validate();
    Object.defineProperty(exports, "KeywordCxt", { enumerable: true, get: function() {
      return validate_1.KeywordCxt;
    } });
    var codegen_1 = require_codegen();
    Object.defineProperty(exports, "_", { enumerable: true, get: function() {
      return codegen_1._;
    } });
    Object.defineProperty(exports, "str", { enumerable: true, get: function() {
      return codegen_1.str;
    } });
    Object.defineProperty(exports, "stringify", { enumerable: true, get: function() {
      return codegen_1.stringify;
    } });
    Object.defineProperty(exports, "nil", { enumerable: true, get: function() {
      return codegen_1.nil;
    } });
    Object.defineProperty(exports, "Name", { enumerable: true, get: function() {
      return codegen_1.Name;
    } });
    Object.defineProperty(exports, "CodeGen", { enumerable: true, get: function() {
      return codegen_1.CodeGen;
    } });
    var validation_error_1 = require_validation_error();
    var ref_error_1 = require_ref_error();
    var rules_1 = require_rules();
    var compile_1 = require_compile();
    var codegen_2 = require_codegen();
    var resolve_1 = require_resolve();
    var dataType_1 = require_dataType();
    var util_1 = require_util();
    var $dataRefSchema = require_data();
    var uri_1 = require_uri();
    var defaultRegExp = (str, flags) => new RegExp(str, flags);
    defaultRegExp.code = "new RegExp";
    var META_IGNORE_OPTIONS = ["removeAdditional", "useDefaults", "coerceTypes"];
    var EXT_SCOPE_NAMES = /* @__PURE__ */ new Set([
      "validate",
      "serialize",
      "parse",
      "wrapper",
      "root",
      "schema",
      "keyword",
      "pattern",
      "formats",
      "validate$data",
      "func",
      "obj",
      "Error"
    ]);
    var removedOptions = {
      errorDataPath: "",
      format: "`validateFormats: false` can be used instead.",
      nullable: '"nullable" keyword is supported by default.',
      jsonPointers: "Deprecated jsPropertySyntax can be used instead.",
      extendRefs: "Deprecated ignoreKeywordsWithRef can be used instead.",
      missingRefs: "Pass empty schema with $id that should be ignored to ajv.addSchema.",
      processCode: "Use option `code: {process: (code, schemaEnv: object) => string}`",
      sourceCode: "Use option `code: {source: true}`",
      strictDefaults: "It is default now, see option `strict`.",
      strictKeywords: "It is default now, see option `strict`.",
      uniqueItems: '"uniqueItems" keyword is always validated.',
      unknownFormats: "Disable strict mode or pass `true` to `ajv.addFormat` (or `formats` option).",
      cache: "Map is used as cache, schema object as key.",
      serialize: "Map is used as cache, schema object as key.",
      ajvErrors: "It is default now."
    };
    var deprecatedOptions = {
      ignoreKeywordsWithRef: "",
      jsPropertySyntax: "",
      unicode: '"minLength"/"maxLength" account for unicode characters by default.'
    };
    var MAX_EXPRESSION = 200;
    function requiredOptions(o) {
      var _a, _b, _c, _d, _e, _f, _g, _h, _j, _k, _l, _m, _o, _p, _q, _r, _s, _t, _u, _v, _w, _x, _y, _z, _0;
      const s = o.strict;
      const _optz = (_a = o.code) === null || _a === void 0 ? void 0 : _a.optimize;
      const optimize = _optz === true || _optz === void 0 ? 1 : _optz || 0;
      const regExp = (_c = (_b = o.code) === null || _b === void 0 ? void 0 : _b.regExp) !== null && _c !== void 0 ? _c : defaultRegExp;
      const uriResolver = (_d = o.uriResolver) !== null && _d !== void 0 ? _d : uri_1.default;
      return {
        strictSchema: (_f = (_e = o.strictSchema) !== null && _e !== void 0 ? _e : s) !== null && _f !== void 0 ? _f : true,
        strictNumbers: (_h = (_g = o.strictNumbers) !== null && _g !== void 0 ? _g : s) !== null && _h !== void 0 ? _h : true,
        strictTypes: (_k = (_j = o.strictTypes) !== null && _j !== void 0 ? _j : s) !== null && _k !== void 0 ? _k : "log",
        strictTuples: (_m = (_l = o.strictTuples) !== null && _l !== void 0 ? _l : s) !== null && _m !== void 0 ? _m : "log",
        strictRequired: (_p = (_o = o.strictRequired) !== null && _o !== void 0 ? _o : s) !== null && _p !== void 0 ? _p : false,
        code: o.code ? { ...o.code, optimize, regExp } : { optimize, regExp },
        loopRequired: (_q = o.loopRequired) !== null && _q !== void 0 ? _q : MAX_EXPRESSION,
        loopEnum: (_r = o.loopEnum) !== null && _r !== void 0 ? _r : MAX_EXPRESSION,
        meta: (_s = o.meta) !== null && _s !== void 0 ? _s : true,
        messages: (_t = o.messages) !== null && _t !== void 0 ? _t : true,
        inlineRefs: (_u = o.inlineRefs) !== null && _u !== void 0 ? _u : true,
        schemaId: (_v = o.schemaId) !== null && _v !== void 0 ? _v : "$id",
        addUsedSchema: (_w = o.addUsedSchema) !== null && _w !== void 0 ? _w : true,
        validateSchema: (_x = o.validateSchema) !== null && _x !== void 0 ? _x : true,
        validateFormats: (_y = o.validateFormats) !== null && _y !== void 0 ? _y : true,
        unicodeRegExp: (_z = o.unicodeRegExp) !== null && _z !== void 0 ? _z : true,
        int32range: (_0 = o.int32range) !== null && _0 !== void 0 ? _0 : true,
        uriResolver
      };
    }
    var Ajv = class {
      constructor(opts = {}) {
        this.schemas = {};
        this.refs = {};
        this.formats = /* @__PURE__ */ Object.create(null);
        this._compilations = /* @__PURE__ */ new Set();
        this._loading = {};
        this._cache = /* @__PURE__ */ new Map();
        opts = this.opts = { ...opts, ...requiredOptions(opts) };
        const { es5, lines } = this.opts.code;
        this.scope = new codegen_2.ValueScope({ scope: {}, prefixes: EXT_SCOPE_NAMES, es5, lines });
        this.logger = getLogger(opts.logger);
        const formatOpt = opts.validateFormats;
        opts.validateFormats = false;
        this.RULES = (0, rules_1.getRules)();
        checkOptions.call(this, removedOptions, opts, "NOT SUPPORTED");
        checkOptions.call(this, deprecatedOptions, opts, "DEPRECATED", "warn");
        this._metaOpts = getMetaSchemaOptions.call(this);
        if (opts.formats)
          addInitialFormats.call(this);
        this._addVocabularies();
        this._addDefaultMetaSchema();
        if (opts.keywords)
          addInitialKeywords.call(this, opts.keywords);
        if (typeof opts.meta == "object")
          this.addMetaSchema(opts.meta);
        addInitialSchemas.call(this);
        opts.validateFormats = formatOpt;
      }
      _addVocabularies() {
        this.addKeyword("$async");
      }
      _addDefaultMetaSchema() {
        const { $data, meta, schemaId } = this.opts;
        let _dataRefSchema = $dataRefSchema;
        if (schemaId === "id") {
          _dataRefSchema = { ...$dataRefSchema };
          _dataRefSchema.id = _dataRefSchema.$id;
          delete _dataRefSchema.$id;
        }
        if (meta && $data)
          this.addMetaSchema(_dataRefSchema, _dataRefSchema[schemaId], false);
      }
      defaultMeta() {
        const { meta, schemaId } = this.opts;
        return this.opts.defaultMeta = typeof meta == "object" ? meta[schemaId] || meta : void 0;
      }
      validate(schemaKeyRef, data) {
        let v;
        if (typeof schemaKeyRef == "string") {
          v = this.getSchema(schemaKeyRef);
          if (!v)
            throw new Error(`no schema with key or ref "${schemaKeyRef}"`);
        } else {
          v = this.compile(schemaKeyRef);
        }
        const valid = v(data);
        if (!("$async" in v))
          this.errors = v.errors;
        return valid;
      }
      compile(schema, _meta) {
        const sch = this._addSchema(schema, _meta);
        return sch.validate || this._compileSchemaEnv(sch);
      }
      compileAsync(schema, meta) {
        if (typeof this.opts.loadSchema != "function") {
          throw new Error("options.loadSchema should be a function");
        }
        const { loadSchema } = this.opts;
        return runCompileAsync.call(this, schema, meta);
        async function runCompileAsync(_schema, _meta) {
          await loadMetaSchema.call(this, _schema.$schema);
          const sch = this._addSchema(_schema, _meta);
          return sch.validate || _compileAsync.call(this, sch);
        }
        async function loadMetaSchema($ref) {
          if ($ref && !this.getSchema($ref)) {
            await runCompileAsync.call(this, { $ref }, true);
          }
        }
        async function _compileAsync(sch) {
          try {
            return this._compileSchemaEnv(sch);
          } catch (e) {
            if (!(e instanceof ref_error_1.default))
              throw e;
            checkLoaded.call(this, e);
            await loadMissingSchema.call(this, e.missingSchema);
            return _compileAsync.call(this, sch);
          }
        }
        function checkLoaded({ missingSchema: ref, missingRef }) {
          if (this.refs[ref]) {
            throw new Error(`AnySchema ${ref} is loaded but ${missingRef} cannot be resolved`);
          }
        }
        async function loadMissingSchema(ref) {
          const _schema = await _loadSchema.call(this, ref);
          if (!this.refs[ref])
            await loadMetaSchema.call(this, _schema.$schema);
          if (!this.refs[ref])
            this.addSchema(_schema, ref, meta);
        }
        async function _loadSchema(ref) {
          const p = this._loading[ref];
          if (p)
            return p;
          try {
            return await (this._loading[ref] = loadSchema(ref));
          } finally {
            delete this._loading[ref];
          }
        }
      }
      // Adds schema to the instance
      addSchema(schema, key, _meta, _validateSchema = this.opts.validateSchema) {
        if (Array.isArray(schema)) {
          for (const sch of schema)
            this.addSchema(sch, void 0, _meta, _validateSchema);
          return this;
        }
        let id;
        if (typeof schema === "object") {
          const { schemaId } = this.opts;
          id = schema[schemaId];
          if (id !== void 0 && typeof id != "string") {
            throw new Error(`schema ${schemaId} must be string`);
          }
        }
        key = (0, resolve_1.normalizeId)(key || id);
        this._checkUnique(key);
        this.schemas[key] = this._addSchema(schema, _meta, key, _validateSchema, true);
        return this;
      }
      // Add schema that will be used to validate other schemas
      // options in META_IGNORE_OPTIONS are alway set to false
      addMetaSchema(schema, key, _validateSchema = this.opts.validateSchema) {
        this.addSchema(schema, key, true, _validateSchema);
        return this;
      }
      //  Validate schema against its meta-schema
      validateSchema(schema, throwOrLogError) {
        if (typeof schema == "boolean")
          return true;
        let $schema;
        $schema = schema.$schema;
        if ($schema !== void 0 && typeof $schema != "string") {
          throw new Error("$schema must be a string");
        }
        $schema = $schema || this.opts.defaultMeta || this.defaultMeta();
        if (!$schema) {
          this.logger.warn("meta-schema not available");
          this.errors = null;
          return true;
        }
        const valid = this.validate($schema, schema);
        if (!valid && throwOrLogError) {
          const message = "schema is invalid: " + this.errorsText();
          if (this.opts.validateSchema === "log")
            this.logger.error(message);
          else
            throw new Error(message);
        }
        return valid;
      }
      // Get compiled schema by `key` or `ref`.
      // (`key` that was passed to `addSchema` or full schema reference - `schema.$id` or resolved id)
      getSchema(keyRef) {
        let sch;
        while (typeof (sch = getSchEnv.call(this, keyRef)) == "string")
          keyRef = sch;
        if (sch === void 0) {
          const { schemaId } = this.opts;
          const root = new compile_1.SchemaEnv({ schema: {}, schemaId });
          sch = compile_1.resolveSchema.call(this, root, keyRef);
          if (!sch)
            return;
          this.refs[keyRef] = sch;
        }
        return sch.validate || this._compileSchemaEnv(sch);
      }
      // Remove cached schema(s).
      // If no parameter is passed all schemas but meta-schemas are removed.
      // If RegExp is passed all schemas with key/id matching pattern but meta-schemas are removed.
      // Even if schema is referenced by other schemas it still can be removed as other schemas have local references.
      removeSchema(schemaKeyRef) {
        if (schemaKeyRef instanceof RegExp) {
          this._removeAllSchemas(this.schemas, schemaKeyRef);
          this._removeAllSchemas(this.refs, schemaKeyRef);
          return this;
        }
        switch (typeof schemaKeyRef) {
          case "undefined":
            this._removeAllSchemas(this.schemas);
            this._removeAllSchemas(this.refs);
            this._cache.clear();
            return this;
          case "string": {
            const sch = getSchEnv.call(this, schemaKeyRef);
            if (typeof sch == "object")
              this._cache.delete(sch.schema);
            delete this.schemas[schemaKeyRef];
            delete this.refs[schemaKeyRef];
            return this;
          }
          case "object": {
            const cacheKey3 = schemaKeyRef;
            this._cache.delete(cacheKey3);
            let id = schemaKeyRef[this.opts.schemaId];
            if (id) {
              id = (0, resolve_1.normalizeId)(id);
              delete this.schemas[id];
              delete this.refs[id];
            }
            return this;
          }
          default:
            throw new Error("ajv.removeSchema: invalid parameter");
        }
      }
      // add "vocabulary" - a collection of keywords
      addVocabulary(definitions) {
        for (const def of definitions)
          this.addKeyword(def);
        return this;
      }
      addKeyword(kwdOrDef, def) {
        let keyword;
        if (typeof kwdOrDef == "string") {
          keyword = kwdOrDef;
          if (typeof def == "object") {
            this.logger.warn("these parameters are deprecated, see docs for addKeyword");
            def.keyword = keyword;
          }
        } else if (typeof kwdOrDef == "object" && def === void 0) {
          def = kwdOrDef;
          keyword = def.keyword;
          if (Array.isArray(keyword) && !keyword.length) {
            throw new Error("addKeywords: keyword must be string or non-empty array");
          }
        } else {
          throw new Error("invalid addKeywords parameters");
        }
        checkKeyword.call(this, keyword, def);
        if (!def) {
          (0, util_1.eachItem)(keyword, (kwd) => addRule.call(this, kwd));
          return this;
        }
        keywordMetaschema.call(this, def);
        const definition = {
          ...def,
          type: (0, dataType_1.getJSONTypes)(def.type),
          schemaType: (0, dataType_1.getJSONTypes)(def.schemaType)
        };
        (0, util_1.eachItem)(keyword, definition.type.length === 0 ? (k) => addRule.call(this, k, definition) : (k) => definition.type.forEach((t) => addRule.call(this, k, definition, t)));
        return this;
      }
      getKeyword(keyword) {
        const rule = this.RULES.all[keyword];
        return typeof rule == "object" ? rule.definition : !!rule;
      }
      // Remove keyword
      removeKeyword(keyword) {
        const { RULES } = this;
        delete RULES.keywords[keyword];
        delete RULES.all[keyword];
        for (const group of RULES.rules) {
          const i = group.rules.findIndex((rule) => rule.keyword === keyword);
          if (i >= 0)
            group.rules.splice(i, 1);
        }
        return this;
      }
      // Add format
      addFormat(name, format) {
        if (typeof format == "string")
          format = new RegExp(format);
        this.formats[name] = format;
        return this;
      }
      errorsText(errors = this.errors, { separator = ", ", dataVar = "data" } = {}) {
        if (!errors || errors.length === 0)
          return "No errors";
        return errors.map((e) => `${dataVar}${e.instancePath} ${e.message}`).reduce((text, msg) => text + separator + msg);
      }
      $dataMetaSchema(metaSchema, keywordsJsonPointers) {
        const rules = this.RULES.all;
        metaSchema = JSON.parse(JSON.stringify(metaSchema));
        for (const jsonPointer of keywordsJsonPointers) {
          const segments = jsonPointer.split("/").slice(1);
          let keywords = metaSchema;
          for (const seg of segments)
            keywords = keywords[seg];
          for (const key in rules) {
            const rule = rules[key];
            if (typeof rule != "object")
              continue;
            const { $data } = rule.definition;
            const schema = keywords[key];
            if ($data && schema)
              keywords[key] = schemaOrData(schema);
          }
        }
        return metaSchema;
      }
      _removeAllSchemas(schemas, regex) {
        for (const keyRef in schemas) {
          const sch = schemas[keyRef];
          if (!regex || regex.test(keyRef)) {
            if (typeof sch == "string") {
              delete schemas[keyRef];
            } else if (sch && !sch.meta) {
              this._cache.delete(sch.schema);
              delete schemas[keyRef];
            }
          }
        }
      }
      _addSchema(schema, meta, baseId, validateSchema2 = this.opts.validateSchema, addSchema = this.opts.addUsedSchema) {
        let id;
        const { schemaId } = this.opts;
        if (typeof schema == "object") {
          id = schema[schemaId];
        } else {
          if (this.opts.jtd)
            throw new Error("schema must be object");
          else if (typeof schema != "boolean")
            throw new Error("schema must be object or boolean");
        }
        let sch = this._cache.get(schema);
        if (sch !== void 0)
          return sch;
        baseId = (0, resolve_1.normalizeId)(id || baseId);
        const localRefs = resolve_1.getSchemaRefs.call(this, schema, baseId);
        sch = new compile_1.SchemaEnv({ schema, schemaId, meta, baseId, localRefs });
        this._cache.set(sch.schema, sch);
        if (addSchema && !baseId.startsWith("#")) {
          if (baseId)
            this._checkUnique(baseId);
          this.refs[baseId] = sch;
        }
        if (validateSchema2)
          this.validateSchema(schema, true);
        return sch;
      }
      _checkUnique(id) {
        if (this.schemas[id] || this.refs[id]) {
          throw new Error(`schema with key or id "${id}" already exists`);
        }
      }
      _compileSchemaEnv(sch) {
        if (sch.meta)
          this._compileMetaSchema(sch);
        else
          compile_1.compileSchema.call(this, sch);
        if (!sch.validate)
          throw new Error("ajv implementation error");
        return sch.validate;
      }
      _compileMetaSchema(sch) {
        const currentOpts = this.opts;
        this.opts = this._metaOpts;
        try {
          compile_1.compileSchema.call(this, sch);
        } finally {
          this.opts = currentOpts;
        }
      }
    };
    Ajv.ValidationError = validation_error_1.default;
    Ajv.MissingRefError = ref_error_1.default;
    exports.default = Ajv;
    function checkOptions(checkOpts, options, msg, log = "error") {
      for (const key in checkOpts) {
        const opt = key;
        if (opt in options)
          this.logger[log](`${msg}: option ${key}. ${checkOpts[opt]}`);
      }
    }
    function getSchEnv(keyRef) {
      keyRef = (0, resolve_1.normalizeId)(keyRef);
      return this.schemas[keyRef] || this.refs[keyRef];
    }
    function addInitialSchemas() {
      const optsSchemas = this.opts.schemas;
      if (!optsSchemas)
        return;
      if (Array.isArray(optsSchemas))
        this.addSchema(optsSchemas);
      else
        for (const key in optsSchemas)
          this.addSchema(optsSchemas[key], key);
    }
    function addInitialFormats() {
      for (const name in this.opts.formats) {
        const format = this.opts.formats[name];
        if (format)
          this.addFormat(name, format);
      }
    }
    function addInitialKeywords(defs) {
      if (Array.isArray(defs)) {
        this.addVocabulary(defs);
        return;
      }
      this.logger.warn("keywords option as map is deprecated, pass array");
      for (const keyword in defs) {
        const def = defs[keyword];
        if (!def.keyword)
          def.keyword = keyword;
        this.addKeyword(def);
      }
    }
    function getMetaSchemaOptions() {
      const metaOpts = { ...this.opts };
      for (const opt of META_IGNORE_OPTIONS)
        delete metaOpts[opt];
      return metaOpts;
    }
    var noLogs = { log() {
    }, warn() {
    }, error() {
    } };
    function getLogger(logger) {
      if (logger === false)
        return noLogs;
      if (logger === void 0)
        return console;
      if (logger.log && logger.warn && logger.error)
        return logger;
      throw new Error("logger must implement log, warn and error methods");
    }
    var KEYWORD_NAME = /^[a-z_$][a-z0-9_$:-]*$/i;
    function checkKeyword(keyword, def) {
      const { RULES } = this;
      (0, util_1.eachItem)(keyword, (kwd) => {
        if (RULES.keywords[kwd])
          throw new Error(`Keyword ${kwd} is already defined`);
        if (!KEYWORD_NAME.test(kwd))
          throw new Error(`Keyword ${kwd} has invalid name`);
      });
      if (!def)
        return;
      if (def.$data && !("code" in def || "validate" in def)) {
        throw new Error('$data keyword must have "code" or "validate" function');
      }
    }
    function addRule(keyword, definition, dataType) {
      var _a;
      const post = definition === null || definition === void 0 ? void 0 : definition.post;
      if (dataType && post)
        throw new Error('keyword with "post" flag cannot have "type"');
      const { RULES } = this;
      let ruleGroup = post ? RULES.post : RULES.rules.find(({ type: t }) => t === dataType);
      if (!ruleGroup) {
        ruleGroup = { type: dataType, rules: [] };
        RULES.rules.push(ruleGroup);
      }
      RULES.keywords[keyword] = true;
      if (!definition)
        return;
      const rule = {
        keyword,
        definition: {
          ...definition,
          type: (0, dataType_1.getJSONTypes)(definition.type),
          schemaType: (0, dataType_1.getJSONTypes)(definition.schemaType)
        }
      };
      if (definition.before)
        addBeforeRule.call(this, ruleGroup, rule, definition.before);
      else
        ruleGroup.rules.push(rule);
      RULES.all[keyword] = rule;
      (_a = definition.implements) === null || _a === void 0 ? void 0 : _a.forEach((kwd) => this.addKeyword(kwd));
    }
    function addBeforeRule(ruleGroup, rule, before) {
      const i = ruleGroup.rules.findIndex((_rule) => _rule.keyword === before);
      if (i >= 0) {
        ruleGroup.rules.splice(i, 0, rule);
      } else {
        ruleGroup.rules.push(rule);
        this.logger.warn(`rule ${before} is not defined`);
      }
    }
    function keywordMetaschema(def) {
      let { metaSchema } = def;
      if (metaSchema === void 0)
        return;
      if (def.$data && this.opts.$data)
        metaSchema = schemaOrData(metaSchema);
      def.validateSchema = this.compile(metaSchema, true);
    }
    var $dataRef = {
      $ref: "https://raw.githubusercontent.com/ajv-validator/ajv/master/lib/refs/data.json#"
    };
    function schemaOrData(schema) {
      return { anyOf: [schema, $dataRef] };
    }
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/core/id.js
var require_id = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/core/id.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    var def = {
      keyword: "id",
      code() {
        throw new Error('NOT SUPPORTED: keyword "id", use "$id" for schema ID');
      }
    };
    exports.default = def;
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/core/ref.js
var require_ref = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/core/ref.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    exports.callRef = exports.getValidate = void 0;
    var ref_error_1 = require_ref_error();
    var code_1 = require_code2();
    var codegen_1 = require_codegen();
    var names_1 = require_names();
    var compile_1 = require_compile();
    var util_1 = require_util();
    var def = {
      keyword: "$ref",
      schemaType: "string",
      code(cxt) {
        const { gen, schema: $ref, it } = cxt;
        const { baseId, schemaEnv: env, validateName, opts, self } = it;
        const { root } = env;
        if (($ref === "#" || $ref === "#/") && baseId === root.baseId)
          return callRootRef();
        const schOrEnv = compile_1.resolveRef.call(self, root, baseId, $ref);
        if (schOrEnv === void 0)
          throw new ref_error_1.default(it.opts.uriResolver, baseId, $ref);
        if (schOrEnv instanceof compile_1.SchemaEnv)
          return callValidate(schOrEnv);
        return inlineRefSchema(schOrEnv);
        function callRootRef() {
          if (env === root)
            return callRef(cxt, validateName, env, env.$async);
          const rootName = gen.scopeValue("root", { ref: root });
          return callRef(cxt, (0, codegen_1._)`${rootName}.validate`, root, root.$async);
        }
        function callValidate(sch) {
          const v = getValidate(cxt, sch);
          callRef(cxt, v, sch, sch.$async);
        }
        function inlineRefSchema(sch) {
          const schName = gen.scopeValue("schema", opts.code.source === true ? { ref: sch, code: (0, codegen_1.stringify)(sch) } : { ref: sch });
          const valid = gen.name("valid");
          const schCxt = cxt.subschema({
            schema: sch,
            dataTypes: [],
            schemaPath: codegen_1.nil,
            topSchemaRef: schName,
            errSchemaPath: $ref
          }, valid);
          cxt.mergeEvaluated(schCxt);
          cxt.ok(valid);
        }
      }
    };
    function getValidate(cxt, sch) {
      const { gen } = cxt;
      return sch.validate ? gen.scopeValue("validate", { ref: sch.validate }) : (0, codegen_1._)`${gen.scopeValue("wrapper", { ref: sch })}.validate`;
    }
    exports.getValidate = getValidate;
    function callRef(cxt, v, sch, $async) {
      const { gen, it } = cxt;
      const { allErrors, schemaEnv: env, opts } = it;
      const passCxt = opts.passContext ? names_1.default.this : codegen_1.nil;
      if ($async)
        callAsyncRef();
      else
        callSyncRef();
      function callAsyncRef() {
        if (!env.$async)
          throw new Error("async schema referenced by sync schema");
        const valid = gen.let("valid");
        gen.try(() => {
          gen.code((0, codegen_1._)`await ${(0, code_1.callValidateCode)(cxt, v, passCxt)}`);
          addEvaluatedFrom(v);
          if (!allErrors)
            gen.assign(valid, true);
        }, (e) => {
          gen.if((0, codegen_1._)`!(${e} instanceof ${it.ValidationError})`, () => gen.throw(e));
          addErrorsFrom(e);
          if (!allErrors)
            gen.assign(valid, false);
        });
        cxt.ok(valid);
      }
      function callSyncRef() {
        cxt.result((0, code_1.callValidateCode)(cxt, v, passCxt), () => addEvaluatedFrom(v), () => addErrorsFrom(v));
      }
      function addErrorsFrom(source) {
        const errs = (0, codegen_1._)`${source}.errors`;
        gen.assign(names_1.default.vErrors, (0, codegen_1._)`${names_1.default.vErrors} === null ? ${errs} : ${names_1.default.vErrors}.concat(${errs})`);
        gen.assign(names_1.default.errors, (0, codegen_1._)`${names_1.default.vErrors}.length`);
      }
      function addEvaluatedFrom(source) {
        var _a;
        if (!it.opts.unevaluated)
          return;
        const schEvaluated = (_a = sch === null || sch === void 0 ? void 0 : sch.validate) === null || _a === void 0 ? void 0 : _a.evaluated;
        if (it.props !== true) {
          if (schEvaluated && !schEvaluated.dynamicProps) {
            if (schEvaluated.props !== void 0) {
              it.props = util_1.mergeEvaluated.props(gen, schEvaluated.props, it.props);
            }
          } else {
            const props = gen.var("props", (0, codegen_1._)`${source}.evaluated.props`);
            it.props = util_1.mergeEvaluated.props(gen, props, it.props, codegen_1.Name);
          }
        }
        if (it.items !== true) {
          if (schEvaluated && !schEvaluated.dynamicItems) {
            if (schEvaluated.items !== void 0) {
              it.items = util_1.mergeEvaluated.items(gen, schEvaluated.items, it.items);
            }
          } else {
            const items = gen.var("items", (0, codegen_1._)`${source}.evaluated.items`);
            it.items = util_1.mergeEvaluated.items(gen, items, it.items, codegen_1.Name);
          }
        }
      }
    }
    exports.callRef = callRef;
    exports.default = def;
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/core/index.js
var require_core2 = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/core/index.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    var id_1 = require_id();
    var ref_1 = require_ref();
    var core = [
      "$schema",
      "$id",
      "$defs",
      "$vocabulary",
      { keyword: "$comment" },
      "definitions",
      id_1.default,
      ref_1.default
    ];
    exports.default = core;
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/validation/limitNumber.js
var require_limitNumber = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/validation/limitNumber.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    var codegen_1 = require_codegen();
    var ops = codegen_1.operators;
    var KWDs = {
      maximum: { okStr: "<=", ok: ops.LTE, fail: ops.GT },
      minimum: { okStr: ">=", ok: ops.GTE, fail: ops.LT },
      exclusiveMaximum: { okStr: "<", ok: ops.LT, fail: ops.GTE },
      exclusiveMinimum: { okStr: ">", ok: ops.GT, fail: ops.LTE }
    };
    var error = {
      message: ({ keyword, schemaCode }) => (0, codegen_1.str)`must be ${KWDs[keyword].okStr} ${schemaCode}`,
      params: ({ keyword, schemaCode }) => (0, codegen_1._)`{comparison: ${KWDs[keyword].okStr}, limit: ${schemaCode}}`
    };
    var def = {
      keyword: Object.keys(KWDs),
      type: "number",
      schemaType: "number",
      $data: true,
      error,
      code(cxt) {
        const { keyword, data, schemaCode } = cxt;
        cxt.fail$data((0, codegen_1._)`${data} ${KWDs[keyword].fail} ${schemaCode} || isNaN(${data})`);
      }
    };
    exports.default = def;
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/validation/multipleOf.js
var require_multipleOf = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/validation/multipleOf.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    var codegen_1 = require_codegen();
    var error = {
      message: ({ schemaCode }) => (0, codegen_1.str)`must be multiple of ${schemaCode}`,
      params: ({ schemaCode }) => (0, codegen_1._)`{multipleOf: ${schemaCode}}`
    };
    var def = {
      keyword: "multipleOf",
      type: "number",
      schemaType: "number",
      $data: true,
      error,
      code(cxt) {
        const { gen, data, schemaCode, it } = cxt;
        const prec = it.opts.multipleOfPrecision;
        const res = gen.let("res");
        const invalid = prec ? (0, codegen_1._)`Math.abs(Math.round(${res}) - ${res}) > 1e-${prec}` : (0, codegen_1._)`${res} !== parseInt(${res})`;
        cxt.fail$data((0, codegen_1._)`(${schemaCode} === 0 || (${res} = ${data}/${schemaCode}, ${invalid}))`);
      }
    };
    exports.default = def;
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/runtime/ucs2length.js
var require_ucs2length = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/runtime/ucs2length.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    function ucs2length(str) {
      const len = str.length;
      let length = 0;
      let pos = 0;
      let value;
      while (pos < len) {
        length++;
        value = str.charCodeAt(pos++);
        if (value >= 55296 && value <= 56319 && pos < len) {
          value = str.charCodeAt(pos);
          if ((value & 64512) === 56320)
            pos++;
        }
      }
      return length;
    }
    exports.default = ucs2length;
    ucs2length.code = 'require("ajv/dist/runtime/ucs2length").default';
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/validation/limitLength.js
var require_limitLength = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/validation/limitLength.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    var codegen_1 = require_codegen();
    var util_1 = require_util();
    var ucs2length_1 = require_ucs2length();
    var error = {
      message({ keyword, schemaCode }) {
        const comp = keyword === "maxLength" ? "more" : "fewer";
        return (0, codegen_1.str)`must NOT have ${comp} than ${schemaCode} characters`;
      },
      params: ({ schemaCode }) => (0, codegen_1._)`{limit: ${schemaCode}}`
    };
    var def = {
      keyword: ["maxLength", "minLength"],
      type: "string",
      schemaType: "number",
      $data: true,
      error,
      code(cxt) {
        const { keyword, data, schemaCode, it } = cxt;
        const op = keyword === "maxLength" ? codegen_1.operators.GT : codegen_1.operators.LT;
        const len = it.opts.unicode === false ? (0, codegen_1._)`${data}.length` : (0, codegen_1._)`${(0, util_1.useFunc)(cxt.gen, ucs2length_1.default)}(${data})`;
        cxt.fail$data((0, codegen_1._)`${len} ${op} ${schemaCode}`);
      }
    };
    exports.default = def;
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/validation/pattern.js
var require_pattern = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/validation/pattern.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    var code_1 = require_code2();
    var util_1 = require_util();
    var codegen_1 = require_codegen();
    var error = {
      message: ({ schemaCode }) => (0, codegen_1.str)`must match pattern "${schemaCode}"`,
      params: ({ schemaCode }) => (0, codegen_1._)`{pattern: ${schemaCode}}`
    };
    var def = {
      keyword: "pattern",
      type: "string",
      schemaType: "string",
      $data: true,
      error,
      code(cxt) {
        const { gen, data, $data, schema, schemaCode, it } = cxt;
        const u = it.opts.unicodeRegExp ? "u" : "";
        if ($data) {
          const { regExp } = it.opts.code;
          const regExpCode = regExp.code === "new RegExp" ? (0, codegen_1._)`new RegExp` : (0, util_1.useFunc)(gen, regExp);
          const valid = gen.let("valid");
          gen.try(() => gen.assign(valid, (0, codegen_1._)`${regExpCode}(${schemaCode}, ${u}).test(${data})`), () => gen.assign(valid, false));
          cxt.fail$data((0, codegen_1._)`!${valid}`);
        } else {
          const regExp = (0, code_1.usePattern)(cxt, schema);
          cxt.fail$data((0, codegen_1._)`!${regExp}.test(${data})`);
        }
      }
    };
    exports.default = def;
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/validation/limitProperties.js
var require_limitProperties = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/validation/limitProperties.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    var codegen_1 = require_codegen();
    var error = {
      message({ keyword, schemaCode }) {
        const comp = keyword === "maxProperties" ? "more" : "fewer";
        return (0, codegen_1.str)`must NOT have ${comp} than ${schemaCode} properties`;
      },
      params: ({ schemaCode }) => (0, codegen_1._)`{limit: ${schemaCode}}`
    };
    var def = {
      keyword: ["maxProperties", "minProperties"],
      type: "object",
      schemaType: "number",
      $data: true,
      error,
      code(cxt) {
        const { keyword, data, schemaCode } = cxt;
        const op = keyword === "maxProperties" ? codegen_1.operators.GT : codegen_1.operators.LT;
        cxt.fail$data((0, codegen_1._)`Object.keys(${data}).length ${op} ${schemaCode}`);
      }
    };
    exports.default = def;
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/validation/required.js
var require_required = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/validation/required.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    var code_1 = require_code2();
    var codegen_1 = require_codegen();
    var util_1 = require_util();
    var error = {
      message: ({ params: { missingProperty } }) => (0, codegen_1.str)`must have required property '${missingProperty}'`,
      params: ({ params: { missingProperty } }) => (0, codegen_1._)`{missingProperty: ${missingProperty}}`
    };
    var def = {
      keyword: "required",
      type: "object",
      schemaType: "array",
      $data: true,
      error,
      code(cxt) {
        const { gen, schema, schemaCode, data, $data, it } = cxt;
        const { opts } = it;
        if (!$data && schema.length === 0)
          return;
        const useLoop = schema.length >= opts.loopRequired;
        if (it.allErrors)
          allErrorsMode();
        else
          exitOnErrorMode();
        if (opts.strictRequired) {
          const props = cxt.parentSchema.properties;
          const { definedProperties } = cxt.it;
          for (const requiredKey of schema) {
            if ((props === null || props === void 0 ? void 0 : props[requiredKey]) === void 0 && !definedProperties.has(requiredKey)) {
              const schemaPath = it.schemaEnv.baseId + it.errSchemaPath;
              const msg = `required property "${requiredKey}" is not defined at "${schemaPath}" (strictRequired)`;
              (0, util_1.checkStrictMode)(it, msg, it.opts.strictRequired);
            }
          }
        }
        function allErrorsMode() {
          if (useLoop || $data) {
            cxt.block$data(codegen_1.nil, loopAllRequired);
          } else {
            for (const prop of schema) {
              (0, code_1.checkReportMissingProp)(cxt, prop);
            }
          }
        }
        function exitOnErrorMode() {
          const missing = gen.let("missing");
          if (useLoop || $data) {
            const valid = gen.let("valid", true);
            cxt.block$data(valid, () => loopUntilMissing(missing, valid));
            cxt.ok(valid);
          } else {
            gen.if((0, code_1.checkMissingProp)(cxt, schema, missing));
            (0, code_1.reportMissingProp)(cxt, missing);
            gen.else();
          }
        }
        function loopAllRequired() {
          gen.forOf("prop", schemaCode, (prop) => {
            cxt.setParams({ missingProperty: prop });
            gen.if((0, code_1.noPropertyInData)(gen, data, prop, opts.ownProperties), () => cxt.error());
          });
        }
        function loopUntilMissing(missing, valid) {
          cxt.setParams({ missingProperty: missing });
          gen.forOf(missing, schemaCode, () => {
            gen.assign(valid, (0, code_1.propertyInData)(gen, data, missing, opts.ownProperties));
            gen.if((0, codegen_1.not)(valid), () => {
              cxt.error();
              gen.break();
            });
          }, codegen_1.nil);
        }
      }
    };
    exports.default = def;
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/validation/limitItems.js
var require_limitItems = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/validation/limitItems.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    var codegen_1 = require_codegen();
    var error = {
      message({ keyword, schemaCode }) {
        const comp = keyword === "maxItems" ? "more" : "fewer";
        return (0, codegen_1.str)`must NOT have ${comp} than ${schemaCode} items`;
      },
      params: ({ schemaCode }) => (0, codegen_1._)`{limit: ${schemaCode}}`
    };
    var def = {
      keyword: ["maxItems", "minItems"],
      type: "array",
      schemaType: "number",
      $data: true,
      error,
      code(cxt) {
        const { keyword, data, schemaCode } = cxt;
        const op = keyword === "maxItems" ? codegen_1.operators.GT : codegen_1.operators.LT;
        cxt.fail$data((0, codegen_1._)`${data}.length ${op} ${schemaCode}`);
      }
    };
    exports.default = def;
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/runtime/equal.js
var require_equal = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/runtime/equal.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    var equal = require_fast_deep_equal();
    equal.code = 'require("ajv/dist/runtime/equal").default';
    exports.default = equal;
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/validation/uniqueItems.js
var require_uniqueItems = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/validation/uniqueItems.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    var dataType_1 = require_dataType();
    var codegen_1 = require_codegen();
    var util_1 = require_util();
    var equal_1 = require_equal();
    var error = {
      message: ({ params: { i, j } }) => (0, codegen_1.str)`must NOT have duplicate items (items ## ${j} and ${i} are identical)`,
      params: ({ params: { i, j } }) => (0, codegen_1._)`{i: ${i}, j: ${j}}`
    };
    var def = {
      keyword: "uniqueItems",
      type: "array",
      schemaType: "boolean",
      $data: true,
      error,
      code(cxt) {
        const { gen, data, $data, schema, parentSchema, schemaCode, it } = cxt;
        if (!$data && !schema)
          return;
        const valid = gen.let("valid");
        const itemTypes = parentSchema.items ? (0, dataType_1.getSchemaTypes)(parentSchema.items) : [];
        cxt.block$data(valid, validateUniqueItems, (0, codegen_1._)`${schemaCode} === false`);
        cxt.ok(valid);
        function validateUniqueItems() {
          const i = gen.let("i", (0, codegen_1._)`${data}.length`);
          const j = gen.let("j");
          cxt.setParams({ i, j });
          gen.assign(valid, true);
          gen.if((0, codegen_1._)`${i} > 1`, () => (canOptimize() ? loopN : loopN2)(i, j));
        }
        function canOptimize() {
          return itemTypes.length > 0 && !itemTypes.some((t) => t === "object" || t === "array");
        }
        function loopN(i, j) {
          const item = gen.name("item");
          const wrongType = (0, dataType_1.checkDataTypes)(itemTypes, item, it.opts.strictNumbers, dataType_1.DataType.Wrong);
          const indices = gen.const("indices", (0, codegen_1._)`{}`);
          gen.for((0, codegen_1._)`;${i}--;`, () => {
            gen.let(item, (0, codegen_1._)`${data}[${i}]`);
            gen.if(wrongType, (0, codegen_1._)`continue`);
            if (itemTypes.length > 1)
              gen.if((0, codegen_1._)`typeof ${item} == "string"`, (0, codegen_1._)`${item} += "_"`);
            gen.if((0, codegen_1._)`typeof ${indices}[${item}] == "number"`, () => {
              gen.assign(j, (0, codegen_1._)`${indices}[${item}]`);
              cxt.error();
              gen.assign(valid, false).break();
            }).code((0, codegen_1._)`${indices}[${item}] = ${i}`);
          });
        }
        function loopN2(i, j) {
          const eql = (0, util_1.useFunc)(gen, equal_1.default);
          const outer = gen.name("outer");
          gen.label(outer).for((0, codegen_1._)`;${i}--;`, () => gen.for((0, codegen_1._)`${j} = ${i}; ${j}--;`, () => gen.if((0, codegen_1._)`${eql}(${data}[${i}], ${data}[${j}])`, () => {
            cxt.error();
            gen.assign(valid, false).break(outer);
          })));
        }
      }
    };
    exports.default = def;
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/validation/const.js
var require_const = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/validation/const.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    var codegen_1 = require_codegen();
    var util_1 = require_util();
    var equal_1 = require_equal();
    var error = {
      message: "must be equal to constant",
      params: ({ schemaCode }) => (0, codegen_1._)`{allowedValue: ${schemaCode}}`
    };
    var def = {
      keyword: "const",
      $data: true,
      error,
      code(cxt) {
        const { gen, data, $data, schemaCode, schema } = cxt;
        if ($data || schema && typeof schema == "object") {
          cxt.fail$data((0, codegen_1._)`!${(0, util_1.useFunc)(gen, equal_1.default)}(${data}, ${schemaCode})`);
        } else {
          cxt.fail((0, codegen_1._)`${schema} !== ${data}`);
        }
      }
    };
    exports.default = def;
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/validation/enum.js
var require_enum = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/validation/enum.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    var codegen_1 = require_codegen();
    var util_1 = require_util();
    var equal_1 = require_equal();
    var error = {
      message: "must be equal to one of the allowed values",
      params: ({ schemaCode }) => (0, codegen_1._)`{allowedValues: ${schemaCode}}`
    };
    var def = {
      keyword: "enum",
      schemaType: "array",
      $data: true,
      error,
      code(cxt) {
        const { gen, data, $data, schema, schemaCode, it } = cxt;
        if (!$data && schema.length === 0)
          throw new Error("enum must have non-empty array");
        const useLoop = schema.length >= it.opts.loopEnum;
        let eql;
        const getEql = () => eql !== null && eql !== void 0 ? eql : eql = (0, util_1.useFunc)(gen, equal_1.default);
        let valid;
        if (useLoop || $data) {
          valid = gen.let("valid");
          cxt.block$data(valid, loopEnum);
        } else {
          if (!Array.isArray(schema))
            throw new Error("ajv implementation error");
          const vSchema = gen.const("vSchema", schemaCode);
          valid = (0, codegen_1.or)(...schema.map((_x, i) => equalCode(vSchema, i)));
        }
        cxt.pass(valid);
        function loopEnum() {
          gen.assign(valid, false);
          gen.forOf("v", schemaCode, (v) => gen.if((0, codegen_1._)`${getEql()}(${data}, ${v})`, () => gen.assign(valid, true).break()));
        }
        function equalCode(vSchema, i) {
          const sch = schema[i];
          return typeof sch === "object" && sch !== null ? (0, codegen_1._)`${getEql()}(${data}, ${vSchema}[${i}])` : (0, codegen_1._)`${data} === ${sch}`;
        }
      }
    };
    exports.default = def;
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/validation/index.js
var require_validation = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/validation/index.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    var limitNumber_1 = require_limitNumber();
    var multipleOf_1 = require_multipleOf();
    var limitLength_1 = require_limitLength();
    var pattern_1 = require_pattern();
    var limitProperties_1 = require_limitProperties();
    var required_1 = require_required();
    var limitItems_1 = require_limitItems();
    var uniqueItems_1 = require_uniqueItems();
    var const_1 = require_const();
    var enum_1 = require_enum();
    var validation = [
      // number
      limitNumber_1.default,
      multipleOf_1.default,
      // string
      limitLength_1.default,
      pattern_1.default,
      // object
      limitProperties_1.default,
      required_1.default,
      // array
      limitItems_1.default,
      uniqueItems_1.default,
      // any
      { keyword: "type", schemaType: ["string", "array"] },
      { keyword: "nullable", schemaType: "boolean" },
      const_1.default,
      enum_1.default
    ];
    exports.default = validation;
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/applicator/additionalItems.js
var require_additionalItems = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/applicator/additionalItems.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    exports.validateAdditionalItems = void 0;
    var codegen_1 = require_codegen();
    var util_1 = require_util();
    var error = {
      message: ({ params: { len } }) => (0, codegen_1.str)`must NOT have more than ${len} items`,
      params: ({ params: { len } }) => (0, codegen_1._)`{limit: ${len}}`
    };
    var def = {
      keyword: "additionalItems",
      type: "array",
      schemaType: ["boolean", "object"],
      before: "uniqueItems",
      error,
      code(cxt) {
        const { parentSchema, it } = cxt;
        const { items } = parentSchema;
        if (!Array.isArray(items)) {
          (0, util_1.checkStrictMode)(it, '"additionalItems" is ignored when "items" is not an array of schemas');
          return;
        }
        validateAdditionalItems(cxt, items);
      }
    };
    function validateAdditionalItems(cxt, items) {
      const { gen, schema, data, keyword, it } = cxt;
      it.items = true;
      const len = gen.const("len", (0, codegen_1._)`${data}.length`);
      if (schema === false) {
        cxt.setParams({ len: items.length });
        cxt.pass((0, codegen_1._)`${len} <= ${items.length}`);
      } else if (typeof schema == "object" && !(0, util_1.alwaysValidSchema)(it, schema)) {
        const valid = gen.var("valid", (0, codegen_1._)`${len} <= ${items.length}`);
        gen.if((0, codegen_1.not)(valid), () => validateItems(valid));
        cxt.ok(valid);
      }
      function validateItems(valid) {
        gen.forRange("i", items.length, len, (i) => {
          cxt.subschema({ keyword, dataProp: i, dataPropType: util_1.Type.Num }, valid);
          if (!it.allErrors)
            gen.if((0, codegen_1.not)(valid), () => gen.break());
        });
      }
    }
    exports.validateAdditionalItems = validateAdditionalItems;
    exports.default = def;
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/applicator/items.js
var require_items = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/applicator/items.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    exports.validateTuple = void 0;
    var codegen_1 = require_codegen();
    var util_1 = require_util();
    var code_1 = require_code2();
    var def = {
      keyword: "items",
      type: "array",
      schemaType: ["object", "array", "boolean"],
      before: "uniqueItems",
      code(cxt) {
        const { schema, it } = cxt;
        if (Array.isArray(schema))
          return validateTuple(cxt, "additionalItems", schema);
        it.items = true;
        if ((0, util_1.alwaysValidSchema)(it, schema))
          return;
        cxt.ok((0, code_1.validateArray)(cxt));
      }
    };
    function validateTuple(cxt, extraItems, schArr = cxt.schema) {
      const { gen, parentSchema, data, keyword, it } = cxt;
      checkStrictTuple(parentSchema);
      if (it.opts.unevaluated && schArr.length && it.items !== true) {
        it.items = util_1.mergeEvaluated.items(gen, schArr.length, it.items);
      }
      const valid = gen.name("valid");
      const len = gen.const("len", (0, codegen_1._)`${data}.length`);
      schArr.forEach((sch, i) => {
        if ((0, util_1.alwaysValidSchema)(it, sch))
          return;
        gen.if((0, codegen_1._)`${len} > ${i}`, () => cxt.subschema({
          keyword,
          schemaProp: i,
          dataProp: i
        }, valid));
        cxt.ok(valid);
      });
      function checkStrictTuple(sch) {
        const { opts, errSchemaPath } = it;
        const l = schArr.length;
        const fullTuple = l === sch.minItems && (l === sch.maxItems || sch[extraItems] === false);
        if (opts.strictTuples && !fullTuple) {
          const msg = `"${keyword}" is ${l}-tuple, but minItems or maxItems/${extraItems} are not specified or different at path "${errSchemaPath}"`;
          (0, util_1.checkStrictMode)(it, msg, opts.strictTuples);
        }
      }
    }
    exports.validateTuple = validateTuple;
    exports.default = def;
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/applicator/prefixItems.js
var require_prefixItems = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/applicator/prefixItems.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    var items_1 = require_items();
    var def = {
      keyword: "prefixItems",
      type: "array",
      schemaType: ["array"],
      before: "uniqueItems",
      code: (cxt) => (0, items_1.validateTuple)(cxt, "items")
    };
    exports.default = def;
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/applicator/items2020.js
var require_items2020 = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/applicator/items2020.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    var codegen_1 = require_codegen();
    var util_1 = require_util();
    var code_1 = require_code2();
    var additionalItems_1 = require_additionalItems();
    var error = {
      message: ({ params: { len } }) => (0, codegen_1.str)`must NOT have more than ${len} items`,
      params: ({ params: { len } }) => (0, codegen_1._)`{limit: ${len}}`
    };
    var def = {
      keyword: "items",
      type: "array",
      schemaType: ["object", "boolean"],
      before: "uniqueItems",
      error,
      code(cxt) {
        const { schema, parentSchema, it } = cxt;
        const { prefixItems } = parentSchema;
        it.items = true;
        if ((0, util_1.alwaysValidSchema)(it, schema))
          return;
        if (prefixItems)
          (0, additionalItems_1.validateAdditionalItems)(cxt, prefixItems);
        else
          cxt.ok((0, code_1.validateArray)(cxt));
      }
    };
    exports.default = def;
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/applicator/contains.js
var require_contains = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/applicator/contains.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    var codegen_1 = require_codegen();
    var util_1 = require_util();
    var error = {
      message: ({ params: { min, max } }) => max === void 0 ? (0, codegen_1.str)`must contain at least ${min} valid item(s)` : (0, codegen_1.str)`must contain at least ${min} and no more than ${max} valid item(s)`,
      params: ({ params: { min, max } }) => max === void 0 ? (0, codegen_1._)`{minContains: ${min}}` : (0, codegen_1._)`{minContains: ${min}, maxContains: ${max}}`
    };
    var def = {
      keyword: "contains",
      type: "array",
      schemaType: ["object", "boolean"],
      before: "uniqueItems",
      trackErrors: true,
      error,
      code(cxt) {
        const { gen, schema, parentSchema, data, it } = cxt;
        let min;
        let max;
        const { minContains, maxContains } = parentSchema;
        if (it.opts.next) {
          min = minContains === void 0 ? 1 : minContains;
          max = maxContains;
        } else {
          min = 1;
        }
        const len = gen.const("len", (0, codegen_1._)`${data}.length`);
        cxt.setParams({ min, max });
        if (max === void 0 && min === 0) {
          (0, util_1.checkStrictMode)(it, `"minContains" == 0 without "maxContains": "contains" keyword ignored`);
          return;
        }
        if (max !== void 0 && min > max) {
          (0, util_1.checkStrictMode)(it, `"minContains" > "maxContains" is always invalid`);
          cxt.fail();
          return;
        }
        if ((0, util_1.alwaysValidSchema)(it, schema)) {
          let cond = (0, codegen_1._)`${len} >= ${min}`;
          if (max !== void 0)
            cond = (0, codegen_1._)`${cond} && ${len} <= ${max}`;
          cxt.pass(cond);
          return;
        }
        it.items = true;
        const valid = gen.name("valid");
        if (max === void 0 && min === 1) {
          validateItems(valid, () => gen.if(valid, () => gen.break()));
        } else if (min === 0) {
          gen.let(valid, true);
          if (max !== void 0)
            gen.if((0, codegen_1._)`${data}.length > 0`, validateItemsWithCount);
        } else {
          gen.let(valid, false);
          validateItemsWithCount();
        }
        cxt.result(valid, () => cxt.reset());
        function validateItemsWithCount() {
          const schValid = gen.name("_valid");
          const count = gen.let("count", 0);
          validateItems(schValid, () => gen.if(schValid, () => checkLimits(count)));
        }
        function validateItems(_valid, block) {
          gen.forRange("i", 0, len, (i) => {
            cxt.subschema({
              keyword: "contains",
              dataProp: i,
              dataPropType: util_1.Type.Num,
              compositeRule: true
            }, _valid);
            block();
          });
        }
        function checkLimits(count) {
          gen.code((0, codegen_1._)`${count}++`);
          if (max === void 0) {
            gen.if((0, codegen_1._)`${count} >= ${min}`, () => gen.assign(valid, true).break());
          } else {
            gen.if((0, codegen_1._)`${count} > ${max}`, () => gen.assign(valid, false).break());
            if (min === 1)
              gen.assign(valid, true);
            else
              gen.if((0, codegen_1._)`${count} >= ${min}`, () => gen.assign(valid, true));
          }
        }
      }
    };
    exports.default = def;
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/applicator/dependencies.js
var require_dependencies = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/applicator/dependencies.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    exports.validateSchemaDeps = exports.validatePropertyDeps = exports.error = void 0;
    var codegen_1 = require_codegen();
    var util_1 = require_util();
    var code_1 = require_code2();
    exports.error = {
      message: ({ params: { property, depsCount, deps } }) => {
        const property_ies = depsCount === 1 ? "property" : "properties";
        return (0, codegen_1.str)`must have ${property_ies} ${deps} when property ${property} is present`;
      },
      params: ({ params: { property, depsCount, deps, missingProperty } }) => (0, codegen_1._)`{property: ${property},
    missingProperty: ${missingProperty},
    depsCount: ${depsCount},
    deps: ${deps}}`
      // TODO change to reference
    };
    var def = {
      keyword: "dependencies",
      type: "object",
      schemaType: "object",
      error: exports.error,
      code(cxt) {
        const [propDeps, schDeps] = splitDependencies(cxt);
        validatePropertyDeps(cxt, propDeps);
        validateSchemaDeps(cxt, schDeps);
      }
    };
    function splitDependencies({ schema }) {
      const propertyDeps = {};
      const schemaDeps = {};
      for (const key in schema) {
        if (key === "__proto__")
          continue;
        const deps = Array.isArray(schema[key]) ? propertyDeps : schemaDeps;
        deps[key] = schema[key];
      }
      return [propertyDeps, schemaDeps];
    }
    function validatePropertyDeps(cxt, propertyDeps = cxt.schema) {
      const { gen, data, it } = cxt;
      if (Object.keys(propertyDeps).length === 0)
        return;
      const missing = gen.let("missing");
      for (const prop in propertyDeps) {
        const deps = propertyDeps[prop];
        if (deps.length === 0)
          continue;
        const hasProperty = (0, code_1.propertyInData)(gen, data, prop, it.opts.ownProperties);
        cxt.setParams({
          property: prop,
          depsCount: deps.length,
          deps: deps.join(", ")
        });
        if (it.allErrors) {
          gen.if(hasProperty, () => {
            for (const depProp of deps) {
              (0, code_1.checkReportMissingProp)(cxt, depProp);
            }
          });
        } else {
          gen.if((0, codegen_1._)`${hasProperty} && (${(0, code_1.checkMissingProp)(cxt, deps, missing)})`);
          (0, code_1.reportMissingProp)(cxt, missing);
          gen.else();
        }
      }
    }
    exports.validatePropertyDeps = validatePropertyDeps;
    function validateSchemaDeps(cxt, schemaDeps = cxt.schema) {
      const { gen, data, keyword, it } = cxt;
      const valid = gen.name("valid");
      for (const prop in schemaDeps) {
        if ((0, util_1.alwaysValidSchema)(it, schemaDeps[prop]))
          continue;
        gen.if(
          (0, code_1.propertyInData)(gen, data, prop, it.opts.ownProperties),
          () => {
            const schCxt = cxt.subschema({ keyword, schemaProp: prop }, valid);
            cxt.mergeValidEvaluated(schCxt, valid);
          },
          () => gen.var(valid, true)
          // TODO var
        );
        cxt.ok(valid);
      }
    }
    exports.validateSchemaDeps = validateSchemaDeps;
    exports.default = def;
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/applicator/propertyNames.js
var require_propertyNames = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/applicator/propertyNames.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    var codegen_1 = require_codegen();
    var util_1 = require_util();
    var error = {
      message: "property name must be valid",
      params: ({ params }) => (0, codegen_1._)`{propertyName: ${params.propertyName}}`
    };
    var def = {
      keyword: "propertyNames",
      type: "object",
      schemaType: ["object", "boolean"],
      error,
      code(cxt) {
        const { gen, schema, data, it } = cxt;
        if ((0, util_1.alwaysValidSchema)(it, schema))
          return;
        const valid = gen.name("valid");
        gen.forIn("key", data, (key) => {
          cxt.setParams({ propertyName: key });
          cxt.subschema({
            keyword: "propertyNames",
            data: key,
            dataTypes: ["string"],
            propertyName: key,
            compositeRule: true
          }, valid);
          gen.if((0, codegen_1.not)(valid), () => {
            cxt.error(true);
            if (!it.allErrors)
              gen.break();
          });
        });
        cxt.ok(valid);
      }
    };
    exports.default = def;
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/applicator/additionalProperties.js
var require_additionalProperties = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/applicator/additionalProperties.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    var code_1 = require_code2();
    var codegen_1 = require_codegen();
    var names_1 = require_names();
    var util_1 = require_util();
    var error = {
      message: "must NOT have additional properties",
      params: ({ params }) => (0, codegen_1._)`{additionalProperty: ${params.additionalProperty}}`
    };
    var def = {
      keyword: "additionalProperties",
      type: ["object"],
      schemaType: ["boolean", "object"],
      allowUndefined: true,
      trackErrors: true,
      error,
      code(cxt) {
        const { gen, schema, parentSchema, data, errsCount, it } = cxt;
        if (!errsCount)
          throw new Error("ajv implementation error");
        const { allErrors, opts } = it;
        it.props = true;
        if (opts.removeAdditional !== "all" && (0, util_1.alwaysValidSchema)(it, schema))
          return;
        const props = (0, code_1.allSchemaProperties)(parentSchema.properties);
        const patProps = (0, code_1.allSchemaProperties)(parentSchema.patternProperties);
        checkAdditionalProperties();
        cxt.ok((0, codegen_1._)`${errsCount} === ${names_1.default.errors}`);
        function checkAdditionalProperties() {
          gen.forIn("key", data, (key) => {
            if (!props.length && !patProps.length)
              additionalPropertyCode(key);
            else
              gen.if(isAdditional(key), () => additionalPropertyCode(key));
          });
        }
        function isAdditional(key) {
          let definedProp;
          if (props.length > 8) {
            const propsSchema = (0, util_1.schemaRefOrVal)(it, parentSchema.properties, "properties");
            definedProp = (0, code_1.isOwnProperty)(gen, propsSchema, key);
          } else if (props.length) {
            definedProp = (0, codegen_1.or)(...props.map((p) => (0, codegen_1._)`${key} === ${p}`));
          } else {
            definedProp = codegen_1.nil;
          }
          if (patProps.length) {
            definedProp = (0, codegen_1.or)(definedProp, ...patProps.map((p) => (0, codegen_1._)`${(0, code_1.usePattern)(cxt, p)}.test(${key})`));
          }
          return (0, codegen_1.not)(definedProp);
        }
        function deleteAdditional(key) {
          gen.code((0, codegen_1._)`delete ${data}[${key}]`);
        }
        function additionalPropertyCode(key) {
          if (opts.removeAdditional === "all" || opts.removeAdditional && schema === false) {
            deleteAdditional(key);
            return;
          }
          if (schema === false) {
            cxt.setParams({ additionalProperty: key });
            cxt.error();
            if (!allErrors)
              gen.break();
            return;
          }
          if (typeof schema == "object" && !(0, util_1.alwaysValidSchema)(it, schema)) {
            const valid = gen.name("valid");
            if (opts.removeAdditional === "failing") {
              applyAdditionalSchema(key, valid, false);
              gen.if((0, codegen_1.not)(valid), () => {
                cxt.reset();
                deleteAdditional(key);
              });
            } else {
              applyAdditionalSchema(key, valid);
              if (!allErrors)
                gen.if((0, codegen_1.not)(valid), () => gen.break());
            }
          }
        }
        function applyAdditionalSchema(key, valid, errors) {
          const subschema = {
            keyword: "additionalProperties",
            dataProp: key,
            dataPropType: util_1.Type.Str
          };
          if (errors === false) {
            Object.assign(subschema, {
              compositeRule: true,
              createErrors: false,
              allErrors: false
            });
          }
          cxt.subschema(subschema, valid);
        }
      }
    };
    exports.default = def;
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/applicator/properties.js
var require_properties = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/applicator/properties.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    var validate_1 = require_validate();
    var code_1 = require_code2();
    var util_1 = require_util();
    var additionalProperties_1 = require_additionalProperties();
    var def = {
      keyword: "properties",
      type: "object",
      schemaType: "object",
      code(cxt) {
        const { gen, schema, parentSchema, data, it } = cxt;
        if (it.opts.removeAdditional === "all" && parentSchema.additionalProperties === void 0) {
          additionalProperties_1.default.code(new validate_1.KeywordCxt(it, additionalProperties_1.default, "additionalProperties"));
        }
        const allProps = (0, code_1.allSchemaProperties)(schema);
        for (const prop of allProps) {
          it.definedProperties.add(prop);
        }
        if (it.opts.unevaluated && allProps.length && it.props !== true) {
          it.props = util_1.mergeEvaluated.props(gen, (0, util_1.toHash)(allProps), it.props);
        }
        const properties = allProps.filter((p) => !(0, util_1.alwaysValidSchema)(it, schema[p]));
        if (properties.length === 0)
          return;
        const valid = gen.name("valid");
        for (const prop of properties) {
          if (hasDefault(prop)) {
            applyPropertySchema(prop);
          } else {
            gen.if((0, code_1.propertyInData)(gen, data, prop, it.opts.ownProperties));
            applyPropertySchema(prop);
            if (!it.allErrors)
              gen.else().var(valid, true);
            gen.endIf();
          }
          cxt.it.definedProperties.add(prop);
          cxt.ok(valid);
        }
        function hasDefault(prop) {
          return it.opts.useDefaults && !it.compositeRule && schema[prop].default !== void 0;
        }
        function applyPropertySchema(prop) {
          cxt.subschema({
            keyword: "properties",
            schemaProp: prop,
            dataProp: prop
          }, valid);
        }
      }
    };
    exports.default = def;
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/applicator/patternProperties.js
var require_patternProperties = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/applicator/patternProperties.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    var code_1 = require_code2();
    var codegen_1 = require_codegen();
    var util_1 = require_util();
    var util_2 = require_util();
    var def = {
      keyword: "patternProperties",
      type: "object",
      schemaType: "object",
      code(cxt) {
        const { gen, schema, data, parentSchema, it } = cxt;
        const { opts } = it;
        const patterns = (0, code_1.allSchemaProperties)(schema);
        const alwaysValidPatterns = patterns.filter((p) => (0, util_1.alwaysValidSchema)(it, schema[p]));
        if (patterns.length === 0 || alwaysValidPatterns.length === patterns.length && (!it.opts.unevaluated || it.props === true)) {
          return;
        }
        const checkProperties = opts.strictSchema && !opts.allowMatchingProperties && parentSchema.properties;
        const valid = gen.name("valid");
        if (it.props !== true && !(it.props instanceof codegen_1.Name)) {
          it.props = (0, util_2.evaluatedPropsToName)(gen, it.props);
        }
        const { props } = it;
        validatePatternProperties();
        function validatePatternProperties() {
          for (const pat of patterns) {
            if (checkProperties)
              checkMatchingProperties(pat);
            if (it.allErrors) {
              validateProperties(pat);
            } else {
              gen.var(valid, true);
              validateProperties(pat);
              gen.if(valid);
            }
          }
        }
        function checkMatchingProperties(pat) {
          for (const prop in checkProperties) {
            if (new RegExp(pat).test(prop)) {
              (0, util_1.checkStrictMode)(it, `property ${prop} matches pattern ${pat} (use allowMatchingProperties)`);
            }
          }
        }
        function validateProperties(pat) {
          gen.forIn("key", data, (key) => {
            gen.if((0, codegen_1._)`${(0, code_1.usePattern)(cxt, pat)}.test(${key})`, () => {
              const alwaysValid = alwaysValidPatterns.includes(pat);
              if (!alwaysValid) {
                cxt.subschema({
                  keyword: "patternProperties",
                  schemaProp: pat,
                  dataProp: key,
                  dataPropType: util_2.Type.Str
                }, valid);
              }
              if (it.opts.unevaluated && props !== true) {
                gen.assign((0, codegen_1._)`${props}[${key}]`, true);
              } else if (!alwaysValid && !it.allErrors) {
                gen.if((0, codegen_1.not)(valid), () => gen.break());
              }
            });
          });
        }
      }
    };
    exports.default = def;
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/applicator/not.js
var require_not = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/applicator/not.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    var util_1 = require_util();
    var def = {
      keyword: "not",
      schemaType: ["object", "boolean"],
      trackErrors: true,
      code(cxt) {
        const { gen, schema, it } = cxt;
        if ((0, util_1.alwaysValidSchema)(it, schema)) {
          cxt.fail();
          return;
        }
        const valid = gen.name("valid");
        cxt.subschema({
          keyword: "not",
          compositeRule: true,
          createErrors: false,
          allErrors: false
        }, valid);
        cxt.failResult(valid, () => cxt.reset(), () => cxt.error());
      },
      error: { message: "must NOT be valid" }
    };
    exports.default = def;
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/applicator/anyOf.js
var require_anyOf = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/applicator/anyOf.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    var code_1 = require_code2();
    var def = {
      keyword: "anyOf",
      schemaType: "array",
      trackErrors: true,
      code: code_1.validateUnion,
      error: { message: "must match a schema in anyOf" }
    };
    exports.default = def;
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/applicator/oneOf.js
var require_oneOf = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/applicator/oneOf.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    var codegen_1 = require_codegen();
    var util_1 = require_util();
    var error = {
      message: "must match exactly one schema in oneOf",
      params: ({ params }) => (0, codegen_1._)`{passingSchemas: ${params.passing}}`
    };
    var def = {
      keyword: "oneOf",
      schemaType: "array",
      trackErrors: true,
      error,
      code(cxt) {
        const { gen, schema, parentSchema, it } = cxt;
        if (!Array.isArray(schema))
          throw new Error("ajv implementation error");
        if (it.opts.discriminator && parentSchema.discriminator)
          return;
        const schArr = schema;
        const valid = gen.let("valid", false);
        const passing = gen.let("passing", null);
        const schValid = gen.name("_valid");
        cxt.setParams({ passing });
        gen.block(validateOneOf);
        cxt.result(valid, () => cxt.reset(), () => cxt.error(true));
        function validateOneOf() {
          schArr.forEach((sch, i) => {
            let schCxt;
            if ((0, util_1.alwaysValidSchema)(it, sch)) {
              gen.var(schValid, true);
            } else {
              schCxt = cxt.subschema({
                keyword: "oneOf",
                schemaProp: i,
                compositeRule: true
              }, schValid);
            }
            if (i > 0) {
              gen.if((0, codegen_1._)`${schValid} && ${valid}`).assign(valid, false).assign(passing, (0, codegen_1._)`[${passing}, ${i}]`).else();
            }
            gen.if(schValid, () => {
              gen.assign(valid, true);
              gen.assign(passing, i);
              if (schCxt)
                cxt.mergeEvaluated(schCxt, codegen_1.Name);
            });
          });
        }
      }
    };
    exports.default = def;
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/applicator/allOf.js
var require_allOf = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/applicator/allOf.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    var util_1 = require_util();
    var def = {
      keyword: "allOf",
      schemaType: "array",
      code(cxt) {
        const { gen, schema, it } = cxt;
        if (!Array.isArray(schema))
          throw new Error("ajv implementation error");
        const valid = gen.name("valid");
        schema.forEach((sch, i) => {
          if ((0, util_1.alwaysValidSchema)(it, sch))
            return;
          const schCxt = cxt.subschema({ keyword: "allOf", schemaProp: i }, valid);
          cxt.ok(valid);
          cxt.mergeEvaluated(schCxt);
        });
      }
    };
    exports.default = def;
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/applicator/if.js
var require_if = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/applicator/if.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    var codegen_1 = require_codegen();
    var util_1 = require_util();
    var error = {
      message: ({ params }) => (0, codegen_1.str)`must match "${params.ifClause}" schema`,
      params: ({ params }) => (0, codegen_1._)`{failingKeyword: ${params.ifClause}}`
    };
    var def = {
      keyword: "if",
      schemaType: ["object", "boolean"],
      trackErrors: true,
      error,
      code(cxt) {
        const { gen, parentSchema, it } = cxt;
        if (parentSchema.then === void 0 && parentSchema.else === void 0) {
          (0, util_1.checkStrictMode)(it, '"if" without "then" and "else" is ignored');
        }
        const hasThen = hasSchema(it, "then");
        const hasElse = hasSchema(it, "else");
        if (!hasThen && !hasElse)
          return;
        const valid = gen.let("valid", true);
        const schValid = gen.name("_valid");
        validateIf();
        cxt.reset();
        if (hasThen && hasElse) {
          const ifClause = gen.let("ifClause");
          cxt.setParams({ ifClause });
          gen.if(schValid, validateClause("then", ifClause), validateClause("else", ifClause));
        } else if (hasThen) {
          gen.if(schValid, validateClause("then"));
        } else {
          gen.if((0, codegen_1.not)(schValid), validateClause("else"));
        }
        cxt.pass(valid, () => cxt.error(true));
        function validateIf() {
          const schCxt = cxt.subschema({
            keyword: "if",
            compositeRule: true,
            createErrors: false,
            allErrors: false
          }, schValid);
          cxt.mergeEvaluated(schCxt);
        }
        function validateClause(keyword, ifClause) {
          return () => {
            const schCxt = cxt.subschema({ keyword }, schValid);
            gen.assign(valid, schValid);
            cxt.mergeValidEvaluated(schCxt, valid);
            if (ifClause)
              gen.assign(ifClause, (0, codegen_1._)`${keyword}`);
            else
              cxt.setParams({ ifClause: keyword });
          };
        }
      }
    };
    function hasSchema(it, keyword) {
      const schema = it.schema[keyword];
      return schema !== void 0 && !(0, util_1.alwaysValidSchema)(it, schema);
    }
    exports.default = def;
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/applicator/thenElse.js
var require_thenElse = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/applicator/thenElse.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    var util_1 = require_util();
    var def = {
      keyword: ["then", "else"],
      schemaType: ["object", "boolean"],
      code({ keyword, parentSchema, it }) {
        if (parentSchema.if === void 0)
          (0, util_1.checkStrictMode)(it, `"${keyword}" without "if" is ignored`);
      }
    };
    exports.default = def;
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/applicator/index.js
var require_applicator = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/applicator/index.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    var additionalItems_1 = require_additionalItems();
    var prefixItems_1 = require_prefixItems();
    var items_1 = require_items();
    var items2020_1 = require_items2020();
    var contains_1 = require_contains();
    var dependencies_1 = require_dependencies();
    var propertyNames_1 = require_propertyNames();
    var additionalProperties_1 = require_additionalProperties();
    var properties_1 = require_properties();
    var patternProperties_1 = require_patternProperties();
    var not_1 = require_not();
    var anyOf_1 = require_anyOf();
    var oneOf_1 = require_oneOf();
    var allOf_1 = require_allOf();
    var if_1 = require_if();
    var thenElse_1 = require_thenElse();
    function getApplicator(draft2020 = false) {
      const applicator = [
        // any
        not_1.default,
        anyOf_1.default,
        oneOf_1.default,
        allOf_1.default,
        if_1.default,
        thenElse_1.default,
        // object
        propertyNames_1.default,
        additionalProperties_1.default,
        dependencies_1.default,
        properties_1.default,
        patternProperties_1.default
      ];
      if (draft2020)
        applicator.push(prefixItems_1.default, items2020_1.default);
      else
        applicator.push(additionalItems_1.default, items_1.default);
      applicator.push(contains_1.default);
      return applicator;
    }
    exports.default = getApplicator;
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/dynamic/dynamicAnchor.js
var require_dynamicAnchor = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/dynamic/dynamicAnchor.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    exports.dynamicAnchor = void 0;
    var codegen_1 = require_codegen();
    var names_1 = require_names();
    var compile_1 = require_compile();
    var ref_1 = require_ref();
    var def = {
      keyword: "$dynamicAnchor",
      schemaType: "string",
      code: (cxt) => dynamicAnchor(cxt, cxt.schema)
    };
    function dynamicAnchor(cxt, anchor) {
      const { gen, it } = cxt;
      it.schemaEnv.root.dynamicAnchors[anchor] = true;
      const v = (0, codegen_1._)`${names_1.default.dynamicAnchors}${(0, codegen_1.getProperty)(anchor)}`;
      const validate = it.errSchemaPath === "#" ? it.validateName : _getValidate(cxt);
      gen.if((0, codegen_1._)`!${v}`, () => gen.assign(v, validate));
    }
    exports.dynamicAnchor = dynamicAnchor;
    function _getValidate(cxt) {
      const { schemaEnv, schema, self } = cxt.it;
      const { root, baseId, localRefs, meta } = schemaEnv.root;
      const { schemaId } = self.opts;
      const sch = new compile_1.SchemaEnv({ schema, schemaId, root, baseId, localRefs, meta });
      compile_1.compileSchema.call(self, sch);
      return (0, ref_1.getValidate)(cxt, sch);
    }
    exports.default = def;
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/dynamic/dynamicRef.js
var require_dynamicRef = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/dynamic/dynamicRef.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    exports.dynamicRef = void 0;
    var codegen_1 = require_codegen();
    var names_1 = require_names();
    var ref_1 = require_ref();
    var def = {
      keyword: "$dynamicRef",
      schemaType: "string",
      code: (cxt) => dynamicRef(cxt, cxt.schema)
    };
    function dynamicRef(cxt, ref) {
      const { gen, keyword, it } = cxt;
      if (ref[0] !== "#")
        throw new Error(`"${keyword}" only supports hash fragment reference`);
      const anchor = ref.slice(1);
      if (it.allErrors) {
        _dynamicRef();
      } else {
        const valid = gen.let("valid", false);
        _dynamicRef(valid);
        cxt.ok(valid);
      }
      function _dynamicRef(valid) {
        if (it.schemaEnv.root.dynamicAnchors[anchor]) {
          const v = gen.let("_v", (0, codegen_1._)`${names_1.default.dynamicAnchors}${(0, codegen_1.getProperty)(anchor)}`);
          gen.if(v, _callRef(v, valid), _callRef(it.validateName, valid));
        } else {
          _callRef(it.validateName, valid)();
        }
      }
      function _callRef(validate, valid) {
        return valid ? () => gen.block(() => {
          (0, ref_1.callRef)(cxt, validate);
          gen.let(valid, true);
        }) : () => (0, ref_1.callRef)(cxt, validate);
      }
    }
    exports.dynamicRef = dynamicRef;
    exports.default = def;
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/dynamic/recursiveAnchor.js
var require_recursiveAnchor = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/dynamic/recursiveAnchor.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    var dynamicAnchor_1 = require_dynamicAnchor();
    var util_1 = require_util();
    var def = {
      keyword: "$recursiveAnchor",
      schemaType: "boolean",
      code(cxt) {
        if (cxt.schema)
          (0, dynamicAnchor_1.dynamicAnchor)(cxt, "");
        else
          (0, util_1.checkStrictMode)(cxt.it, "$recursiveAnchor: false is ignored");
      }
    };
    exports.default = def;
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/dynamic/recursiveRef.js
var require_recursiveRef = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/dynamic/recursiveRef.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    var dynamicRef_1 = require_dynamicRef();
    var def = {
      keyword: "$recursiveRef",
      schemaType: "string",
      code: (cxt) => (0, dynamicRef_1.dynamicRef)(cxt, cxt.schema)
    };
    exports.default = def;
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/dynamic/index.js
var require_dynamic = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/dynamic/index.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    var dynamicAnchor_1 = require_dynamicAnchor();
    var dynamicRef_1 = require_dynamicRef();
    var recursiveAnchor_1 = require_recursiveAnchor();
    var recursiveRef_1 = require_recursiveRef();
    var dynamic = [dynamicAnchor_1.default, dynamicRef_1.default, recursiveAnchor_1.default, recursiveRef_1.default];
    exports.default = dynamic;
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/validation/dependentRequired.js
var require_dependentRequired = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/validation/dependentRequired.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    var dependencies_1 = require_dependencies();
    var def = {
      keyword: "dependentRequired",
      type: "object",
      schemaType: "object",
      error: dependencies_1.error,
      code: (cxt) => (0, dependencies_1.validatePropertyDeps)(cxt)
    };
    exports.default = def;
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/applicator/dependentSchemas.js
var require_dependentSchemas = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/applicator/dependentSchemas.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    var dependencies_1 = require_dependencies();
    var def = {
      keyword: "dependentSchemas",
      type: "object",
      schemaType: "object",
      code: (cxt) => (0, dependencies_1.validateSchemaDeps)(cxt)
    };
    exports.default = def;
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/validation/limitContains.js
var require_limitContains = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/validation/limitContains.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    var util_1 = require_util();
    var def = {
      keyword: ["maxContains", "minContains"],
      type: "array",
      schemaType: "number",
      code({ keyword, parentSchema, it }) {
        if (parentSchema.contains === void 0) {
          (0, util_1.checkStrictMode)(it, `"${keyword}" without "contains" is ignored`);
        }
      }
    };
    exports.default = def;
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/next.js
var require_next = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/next.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    var dependentRequired_1 = require_dependentRequired();
    var dependentSchemas_1 = require_dependentSchemas();
    var limitContains_1 = require_limitContains();
    var next = [dependentRequired_1.default, dependentSchemas_1.default, limitContains_1.default];
    exports.default = next;
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/unevaluated/unevaluatedProperties.js
var require_unevaluatedProperties = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/unevaluated/unevaluatedProperties.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    var codegen_1 = require_codegen();
    var util_1 = require_util();
    var names_1 = require_names();
    var error = {
      message: "must NOT have unevaluated properties",
      params: ({ params }) => (0, codegen_1._)`{unevaluatedProperty: ${params.unevaluatedProperty}}`
    };
    var def = {
      keyword: "unevaluatedProperties",
      type: "object",
      schemaType: ["boolean", "object"],
      trackErrors: true,
      error,
      code(cxt) {
        const { gen, schema, data, errsCount, it } = cxt;
        if (!errsCount)
          throw new Error("ajv implementation error");
        const { allErrors, props } = it;
        if (props instanceof codegen_1.Name) {
          gen.if((0, codegen_1._)`${props} !== true`, () => gen.forIn("key", data, (key) => gen.if(unevaluatedDynamic(props, key), () => unevaluatedPropCode(key))));
        } else if (props !== true) {
          gen.forIn("key", data, (key) => props === void 0 ? unevaluatedPropCode(key) : gen.if(unevaluatedStatic(props, key), () => unevaluatedPropCode(key)));
        }
        it.props = true;
        cxt.ok((0, codegen_1._)`${errsCount} === ${names_1.default.errors}`);
        function unevaluatedPropCode(key) {
          if (schema === false) {
            cxt.setParams({ unevaluatedProperty: key });
            cxt.error();
            if (!allErrors)
              gen.break();
            return;
          }
          if (!(0, util_1.alwaysValidSchema)(it, schema)) {
            const valid = gen.name("valid");
            cxt.subschema({
              keyword: "unevaluatedProperties",
              dataProp: key,
              dataPropType: util_1.Type.Str
            }, valid);
            if (!allErrors)
              gen.if((0, codegen_1.not)(valid), () => gen.break());
          }
        }
        function unevaluatedDynamic(evaluatedProps, key) {
          return (0, codegen_1._)`!${evaluatedProps} || !${evaluatedProps}[${key}]`;
        }
        function unevaluatedStatic(evaluatedProps, key) {
          const ps = [];
          for (const p in evaluatedProps) {
            if (evaluatedProps[p] === true)
              ps.push((0, codegen_1._)`${key} !== ${p}`);
          }
          return (0, codegen_1.and)(...ps);
        }
      }
    };
    exports.default = def;
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/unevaluated/unevaluatedItems.js
var require_unevaluatedItems = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/unevaluated/unevaluatedItems.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    var codegen_1 = require_codegen();
    var util_1 = require_util();
    var error = {
      message: ({ params: { len } }) => (0, codegen_1.str)`must NOT have more than ${len} items`,
      params: ({ params: { len } }) => (0, codegen_1._)`{limit: ${len}}`
    };
    var def = {
      keyword: "unevaluatedItems",
      type: "array",
      schemaType: ["boolean", "object"],
      error,
      code(cxt) {
        const { gen, schema, data, it } = cxt;
        const items = it.items || 0;
        if (items === true)
          return;
        const len = gen.const("len", (0, codegen_1._)`${data}.length`);
        if (schema === false) {
          cxt.setParams({ len: items });
          cxt.fail((0, codegen_1._)`${len} > ${items}`);
        } else if (typeof schema == "object" && !(0, util_1.alwaysValidSchema)(it, schema)) {
          const valid = gen.var("valid", (0, codegen_1._)`${len} <= ${items}`);
          gen.if((0, codegen_1.not)(valid), () => validateItems(valid, items));
          cxt.ok(valid);
        }
        it.items = true;
        function validateItems(valid, from) {
          gen.forRange("i", from, len, (i) => {
            cxt.subschema({ keyword: "unevaluatedItems", dataProp: i, dataPropType: util_1.Type.Num }, valid);
            if (!it.allErrors)
              gen.if((0, codegen_1.not)(valid), () => gen.break());
          });
        }
      }
    };
    exports.default = def;
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/unevaluated/index.js
var require_unevaluated = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/unevaluated/index.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    var unevaluatedProperties_1 = require_unevaluatedProperties();
    var unevaluatedItems_1 = require_unevaluatedItems();
    var unevaluated = [unevaluatedProperties_1.default, unevaluatedItems_1.default];
    exports.default = unevaluated;
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/format/format.js
var require_format = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/format/format.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    var codegen_1 = require_codegen();
    var error = {
      message: ({ schemaCode }) => (0, codegen_1.str)`must match format "${schemaCode}"`,
      params: ({ schemaCode }) => (0, codegen_1._)`{format: ${schemaCode}}`
    };
    var def = {
      keyword: "format",
      type: ["number", "string"],
      schemaType: "string",
      $data: true,
      error,
      code(cxt, ruleType) {
        const { gen, data, $data, schema, schemaCode, it } = cxt;
        const { opts, errSchemaPath, schemaEnv, self } = it;
        if (!opts.validateFormats)
          return;
        if ($data)
          validate$DataFormat();
        else
          validateFormat();
        function validate$DataFormat() {
          const fmts = gen.scopeValue("formats", {
            ref: self.formats,
            code: opts.code.formats
          });
          const fDef = gen.const("fDef", (0, codegen_1._)`${fmts}[${schemaCode}]`);
          const fType = gen.let("fType");
          const format = gen.let("format");
          gen.if((0, codegen_1._)`typeof ${fDef} == "object" && !(${fDef} instanceof RegExp)`, () => gen.assign(fType, (0, codegen_1._)`${fDef}.type || "string"`).assign(format, (0, codegen_1._)`${fDef}.validate`), () => gen.assign(fType, (0, codegen_1._)`"string"`).assign(format, fDef));
          cxt.fail$data((0, codegen_1.or)(unknownFmt(), invalidFmt()));
          function unknownFmt() {
            if (opts.strictSchema === false)
              return codegen_1.nil;
            return (0, codegen_1._)`${schemaCode} && !${format}`;
          }
          function invalidFmt() {
            const callFormat = schemaEnv.$async ? (0, codegen_1._)`(${fDef}.async ? await ${format}(${data}) : ${format}(${data}))` : (0, codegen_1._)`${format}(${data})`;
            const validData = (0, codegen_1._)`(typeof ${format} == "function" ? ${callFormat} : ${format}.test(${data}))`;
            return (0, codegen_1._)`${format} && ${format} !== true && ${fType} === ${ruleType} && !${validData}`;
          }
        }
        function validateFormat() {
          const formatDef = self.formats[schema];
          if (!formatDef) {
            unknownFormat();
            return;
          }
          if (formatDef === true)
            return;
          const [fmtType, format, fmtRef] = getFormat(formatDef);
          if (fmtType === ruleType)
            cxt.pass(validCondition());
          function unknownFormat() {
            if (opts.strictSchema === false) {
              self.logger.warn(unknownMsg());
              return;
            }
            throw new Error(unknownMsg());
            function unknownMsg() {
              return `unknown format "${schema}" ignored in schema at path "${errSchemaPath}"`;
            }
          }
          function getFormat(fmtDef) {
            const code = fmtDef instanceof RegExp ? (0, codegen_1.regexpCode)(fmtDef) : opts.code.formats ? (0, codegen_1._)`${opts.code.formats}${(0, codegen_1.getProperty)(schema)}` : void 0;
            const fmt2 = gen.scopeValue("formats", { key: schema, ref: fmtDef, code });
            if (typeof fmtDef == "object" && !(fmtDef instanceof RegExp)) {
              return [fmtDef.type || "string", fmtDef.validate, (0, codegen_1._)`${fmt2}.validate`];
            }
            return ["string", fmtDef, fmt2];
          }
          function validCondition() {
            if (typeof formatDef == "object" && !(formatDef instanceof RegExp) && formatDef.async) {
              if (!schemaEnv.$async)
                throw new Error("async format in sync schema");
              return (0, codegen_1._)`await ${fmtRef}(${data})`;
            }
            return typeof format == "function" ? (0, codegen_1._)`${fmtRef}(${data})` : (0, codegen_1._)`${fmtRef}.test(${data})`;
          }
        }
      }
    };
    exports.default = def;
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/format/index.js
var require_format2 = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/format/index.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    var format_1 = require_format();
    var format = [format_1.default];
    exports.default = format;
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/metadata.js
var require_metadata = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/metadata.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    exports.contentVocabulary = exports.metadataVocabulary = void 0;
    exports.metadataVocabulary = [
      "title",
      "description",
      "default",
      "deprecated",
      "readOnly",
      "writeOnly",
      "examples"
    ];
    exports.contentVocabulary = [
      "contentMediaType",
      "contentEncoding",
      "contentSchema"
    ];
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/draft2020.js
var require_draft2020 = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/draft2020.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    var core_1 = require_core2();
    var validation_1 = require_validation();
    var applicator_1 = require_applicator();
    var dynamic_1 = require_dynamic();
    var next_1 = require_next();
    var unevaluated_1 = require_unevaluated();
    var format_1 = require_format2();
    var metadata_1 = require_metadata();
    var draft2020Vocabularies = [
      dynamic_1.default,
      core_1.default,
      validation_1.default,
      (0, applicator_1.default)(true),
      format_1.default,
      metadata_1.metadataVocabulary,
      metadata_1.contentVocabulary,
      next_1.default,
      unevaluated_1.default
    ];
    exports.default = draft2020Vocabularies;
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/discriminator/types.js
var require_types = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/discriminator/types.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    exports.DiscrError = void 0;
    var DiscrError;
    (function(DiscrError2) {
      DiscrError2["Tag"] = "tag";
      DiscrError2["Mapping"] = "mapping";
    })(DiscrError || (exports.DiscrError = DiscrError = {}));
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/discriminator/index.js
var require_discriminator = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/discriminator/index.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    var codegen_1 = require_codegen();
    var types_1 = require_types();
    var compile_1 = require_compile();
    var ref_error_1 = require_ref_error();
    var util_1 = require_util();
    var error = {
      message: ({ params: { discrError, tagName } }) => discrError === types_1.DiscrError.Tag ? `tag "${tagName}" must be string` : `value of tag "${tagName}" must be in oneOf`,
      params: ({ params: { discrError, tag, tagName } }) => (0, codegen_1._)`{error: ${discrError}, tag: ${tagName}, tagValue: ${tag}}`
    };
    var def = {
      keyword: "discriminator",
      type: "object",
      schemaType: "object",
      error,
      code(cxt) {
        const { gen, data, schema, parentSchema, it } = cxt;
        const { oneOf } = parentSchema;
        if (!it.opts.discriminator) {
          throw new Error("discriminator: requires discriminator option");
        }
        const tagName = schema.propertyName;
        if (typeof tagName != "string")
          throw new Error("discriminator: requires propertyName");
        if (schema.mapping)
          throw new Error("discriminator: mapping is not supported");
        if (!oneOf)
          throw new Error("discriminator: requires oneOf keyword");
        const valid = gen.let("valid", false);
        const tag = gen.const("tag", (0, codegen_1._)`${data}${(0, codegen_1.getProperty)(tagName)}`);
        gen.if((0, codegen_1._)`typeof ${tag} == "string"`, () => validateMapping(), () => cxt.error(false, { discrError: types_1.DiscrError.Tag, tag, tagName }));
        cxt.ok(valid);
        function validateMapping() {
          const mapping = getMapping();
          gen.if(false);
          for (const tagValue in mapping) {
            gen.elseIf((0, codegen_1._)`${tag} === ${tagValue}`);
            gen.assign(valid, applyTagSchema(mapping[tagValue]));
          }
          gen.else();
          cxt.error(false, { discrError: types_1.DiscrError.Mapping, tag, tagName });
          gen.endIf();
        }
        function applyTagSchema(schemaProp) {
          const _valid = gen.name("valid");
          const schCxt = cxt.subschema({ keyword: "oneOf", schemaProp }, _valid);
          cxt.mergeEvaluated(schCxt, codegen_1.Name);
          return _valid;
        }
        function getMapping() {
          var _a;
          const oneOfMapping = {};
          const topRequired = hasRequired(parentSchema);
          let tagRequired = true;
          for (let i = 0; i < oneOf.length; i++) {
            let sch = oneOf[i];
            if ((sch === null || sch === void 0 ? void 0 : sch.$ref) && !(0, util_1.schemaHasRulesButRef)(sch, it.self.RULES)) {
              const ref = sch.$ref;
              sch = compile_1.resolveRef.call(it.self, it.schemaEnv.root, it.baseId, ref);
              if (sch instanceof compile_1.SchemaEnv)
                sch = sch.schema;
              if (sch === void 0)
                throw new ref_error_1.default(it.opts.uriResolver, it.baseId, ref);
            }
            const propSch = (_a = sch === null || sch === void 0 ? void 0 : sch.properties) === null || _a === void 0 ? void 0 : _a[tagName];
            if (typeof propSch != "object") {
              throw new Error(`discriminator: oneOf subschemas (or referenced schemas) must have "properties/${tagName}"`);
            }
            tagRequired = tagRequired && (topRequired || hasRequired(sch));
            addMappings(propSch, i);
          }
          if (!tagRequired)
            throw new Error(`discriminator: "${tagName}" must be required`);
          return oneOfMapping;
          function hasRequired({ required }) {
            return Array.isArray(required) && required.includes(tagName);
          }
          function addMappings(sch, i) {
            if (sch.const) {
              addMapping(sch.const, i);
            } else if (sch.enum) {
              for (const tagValue of sch.enum) {
                addMapping(tagValue, i);
              }
            } else {
              throw new Error(`discriminator: "properties/${tagName}" must have "const" or "enum"`);
            }
          }
          function addMapping(tagValue, i) {
            if (typeof tagValue != "string" || tagValue in oneOfMapping) {
              throw new Error(`discriminator: "${tagName}" values must be unique strings`);
            }
            oneOfMapping[tagValue] = i;
          }
        }
      }
    };
    exports.default = def;
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/refs/json-schema-2020-12/schema.json
var require_schema = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/refs/json-schema-2020-12/schema.json"(exports, module) {
    module.exports = {
      $schema: "https://json-schema.org/draft/2020-12/schema",
      $id: "https://json-schema.org/draft/2020-12/schema",
      $vocabulary: {
        "https://json-schema.org/draft/2020-12/vocab/core": true,
        "https://json-schema.org/draft/2020-12/vocab/applicator": true,
        "https://json-schema.org/draft/2020-12/vocab/unevaluated": true,
        "https://json-schema.org/draft/2020-12/vocab/validation": true,
        "https://json-schema.org/draft/2020-12/vocab/meta-data": true,
        "https://json-schema.org/draft/2020-12/vocab/format-annotation": true,
        "https://json-schema.org/draft/2020-12/vocab/content": true
      },
      $dynamicAnchor: "meta",
      title: "Core and Validation specifications meta-schema",
      allOf: [
        { $ref: "meta/core" },
        { $ref: "meta/applicator" },
        { $ref: "meta/unevaluated" },
        { $ref: "meta/validation" },
        { $ref: "meta/meta-data" },
        { $ref: "meta/format-annotation" },
        { $ref: "meta/content" }
      ],
      type: ["object", "boolean"],
      $comment: "This meta-schema also defines keywords that have appeared in previous drafts in order to prevent incompatible extensions as they remain in common use.",
      properties: {
        definitions: {
          $comment: '"definitions" has been replaced by "$defs".',
          type: "object",
          additionalProperties: { $dynamicRef: "#meta" },
          deprecated: true,
          default: {}
        },
        dependencies: {
          $comment: '"dependencies" has been split and replaced by "dependentSchemas" and "dependentRequired" in order to serve their differing semantics.',
          type: "object",
          additionalProperties: {
            anyOf: [{ $dynamicRef: "#meta" }, { $ref: "meta/validation#/$defs/stringArray" }]
          },
          deprecated: true,
          default: {}
        },
        $recursiveAnchor: {
          $comment: '"$recursiveAnchor" has been replaced by "$dynamicAnchor".',
          $ref: "meta/core#/$defs/anchorString",
          deprecated: true
        },
        $recursiveRef: {
          $comment: '"$recursiveRef" has been replaced by "$dynamicRef".',
          $ref: "meta/core#/$defs/uriReferenceString",
          deprecated: true
        }
      }
    };
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/refs/json-schema-2020-12/meta/applicator.json
var require_applicator2 = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/refs/json-schema-2020-12/meta/applicator.json"(exports, module) {
    module.exports = {
      $schema: "https://json-schema.org/draft/2020-12/schema",
      $id: "https://json-schema.org/draft/2020-12/meta/applicator",
      $vocabulary: {
        "https://json-schema.org/draft/2020-12/vocab/applicator": true
      },
      $dynamicAnchor: "meta",
      title: "Applicator vocabulary meta-schema",
      type: ["object", "boolean"],
      properties: {
        prefixItems: { $ref: "#/$defs/schemaArray" },
        items: { $dynamicRef: "#meta" },
        contains: { $dynamicRef: "#meta" },
        additionalProperties: { $dynamicRef: "#meta" },
        properties: {
          type: "object",
          additionalProperties: { $dynamicRef: "#meta" },
          default: {}
        },
        patternProperties: {
          type: "object",
          additionalProperties: { $dynamicRef: "#meta" },
          propertyNames: { format: "regex" },
          default: {}
        },
        dependentSchemas: {
          type: "object",
          additionalProperties: { $dynamicRef: "#meta" },
          default: {}
        },
        propertyNames: { $dynamicRef: "#meta" },
        if: { $dynamicRef: "#meta" },
        then: { $dynamicRef: "#meta" },
        else: { $dynamicRef: "#meta" },
        allOf: { $ref: "#/$defs/schemaArray" },
        anyOf: { $ref: "#/$defs/schemaArray" },
        oneOf: { $ref: "#/$defs/schemaArray" },
        not: { $dynamicRef: "#meta" }
      },
      $defs: {
        schemaArray: {
          type: "array",
          minItems: 1,
          items: { $dynamicRef: "#meta" }
        }
      }
    };
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/refs/json-schema-2020-12/meta/unevaluated.json
var require_unevaluated2 = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/refs/json-schema-2020-12/meta/unevaluated.json"(exports, module) {
    module.exports = {
      $schema: "https://json-schema.org/draft/2020-12/schema",
      $id: "https://json-schema.org/draft/2020-12/meta/unevaluated",
      $vocabulary: {
        "https://json-schema.org/draft/2020-12/vocab/unevaluated": true
      },
      $dynamicAnchor: "meta",
      title: "Unevaluated applicator vocabulary meta-schema",
      type: ["object", "boolean"],
      properties: {
        unevaluatedItems: { $dynamicRef: "#meta" },
        unevaluatedProperties: { $dynamicRef: "#meta" }
      }
    };
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/refs/json-schema-2020-12/meta/content.json
var require_content = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/refs/json-schema-2020-12/meta/content.json"(exports, module) {
    module.exports = {
      $schema: "https://json-schema.org/draft/2020-12/schema",
      $id: "https://json-schema.org/draft/2020-12/meta/content",
      $vocabulary: {
        "https://json-schema.org/draft/2020-12/vocab/content": true
      },
      $dynamicAnchor: "meta",
      title: "Content vocabulary meta-schema",
      type: ["object", "boolean"],
      properties: {
        contentEncoding: { type: "string" },
        contentMediaType: { type: "string" },
        contentSchema: { $dynamicRef: "#meta" }
      }
    };
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/refs/json-schema-2020-12/meta/core.json
var require_core3 = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/refs/json-schema-2020-12/meta/core.json"(exports, module) {
    module.exports = {
      $schema: "https://json-schema.org/draft/2020-12/schema",
      $id: "https://json-schema.org/draft/2020-12/meta/core",
      $vocabulary: {
        "https://json-schema.org/draft/2020-12/vocab/core": true
      },
      $dynamicAnchor: "meta",
      title: "Core vocabulary meta-schema",
      type: ["object", "boolean"],
      properties: {
        $id: {
          $ref: "#/$defs/uriReferenceString",
          $comment: "Non-empty fragments not allowed.",
          pattern: "^[^#]*#?$"
        },
        $schema: { $ref: "#/$defs/uriString" },
        $ref: { $ref: "#/$defs/uriReferenceString" },
        $anchor: { $ref: "#/$defs/anchorString" },
        $dynamicRef: { $ref: "#/$defs/uriReferenceString" },
        $dynamicAnchor: { $ref: "#/$defs/anchorString" },
        $vocabulary: {
          type: "object",
          propertyNames: { $ref: "#/$defs/uriString" },
          additionalProperties: {
            type: "boolean"
          }
        },
        $comment: {
          type: "string"
        },
        $defs: {
          type: "object",
          additionalProperties: { $dynamicRef: "#meta" }
        }
      },
      $defs: {
        anchorString: {
          type: "string",
          pattern: "^[A-Za-z_][-A-Za-z0-9._]*$"
        },
        uriString: {
          type: "string",
          format: "uri"
        },
        uriReferenceString: {
          type: "string",
          format: "uri-reference"
        }
      }
    };
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/refs/json-schema-2020-12/meta/format-annotation.json
var require_format_annotation = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/refs/json-schema-2020-12/meta/format-annotation.json"(exports, module) {
    module.exports = {
      $schema: "https://json-schema.org/draft/2020-12/schema",
      $id: "https://json-schema.org/draft/2020-12/meta/format-annotation",
      $vocabulary: {
        "https://json-schema.org/draft/2020-12/vocab/format-annotation": true
      },
      $dynamicAnchor: "meta",
      title: "Format vocabulary meta-schema for annotation results",
      type: ["object", "boolean"],
      properties: {
        format: { type: "string" }
      }
    };
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/refs/json-schema-2020-12/meta/meta-data.json
var require_meta_data = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/refs/json-schema-2020-12/meta/meta-data.json"(exports, module) {
    module.exports = {
      $schema: "https://json-schema.org/draft/2020-12/schema",
      $id: "https://json-schema.org/draft/2020-12/meta/meta-data",
      $vocabulary: {
        "https://json-schema.org/draft/2020-12/vocab/meta-data": true
      },
      $dynamicAnchor: "meta",
      title: "Meta-data vocabulary meta-schema",
      type: ["object", "boolean"],
      properties: {
        title: {
          type: "string"
        },
        description: {
          type: "string"
        },
        default: true,
        deprecated: {
          type: "boolean",
          default: false
        },
        readOnly: {
          type: "boolean",
          default: false
        },
        writeOnly: {
          type: "boolean",
          default: false
        },
        examples: {
          type: "array",
          items: true
        }
      }
    };
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/refs/json-schema-2020-12/meta/validation.json
var require_validation2 = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/refs/json-schema-2020-12/meta/validation.json"(exports, module) {
    module.exports = {
      $schema: "https://json-schema.org/draft/2020-12/schema",
      $id: "https://json-schema.org/draft/2020-12/meta/validation",
      $vocabulary: {
        "https://json-schema.org/draft/2020-12/vocab/validation": true
      },
      $dynamicAnchor: "meta",
      title: "Validation vocabulary meta-schema",
      type: ["object", "boolean"],
      properties: {
        type: {
          anyOf: [
            { $ref: "#/$defs/simpleTypes" },
            {
              type: "array",
              items: { $ref: "#/$defs/simpleTypes" },
              minItems: 1,
              uniqueItems: true
            }
          ]
        },
        const: true,
        enum: {
          type: "array",
          items: true
        },
        multipleOf: {
          type: "number",
          exclusiveMinimum: 0
        },
        maximum: {
          type: "number"
        },
        exclusiveMaximum: {
          type: "number"
        },
        minimum: {
          type: "number"
        },
        exclusiveMinimum: {
          type: "number"
        },
        maxLength: { $ref: "#/$defs/nonNegativeInteger" },
        minLength: { $ref: "#/$defs/nonNegativeIntegerDefault0" },
        pattern: {
          type: "string",
          format: "regex"
        },
        maxItems: { $ref: "#/$defs/nonNegativeInteger" },
        minItems: { $ref: "#/$defs/nonNegativeIntegerDefault0" },
        uniqueItems: {
          type: "boolean",
          default: false
        },
        maxContains: { $ref: "#/$defs/nonNegativeInteger" },
        minContains: {
          $ref: "#/$defs/nonNegativeInteger",
          default: 1
        },
        maxProperties: { $ref: "#/$defs/nonNegativeInteger" },
        minProperties: { $ref: "#/$defs/nonNegativeIntegerDefault0" },
        required: { $ref: "#/$defs/stringArray" },
        dependentRequired: {
          type: "object",
          additionalProperties: {
            $ref: "#/$defs/stringArray"
          }
        }
      },
      $defs: {
        nonNegativeInteger: {
          type: "integer",
          minimum: 0
        },
        nonNegativeIntegerDefault0: {
          $ref: "#/$defs/nonNegativeInteger",
          default: 0
        },
        simpleTypes: {
          enum: ["array", "boolean", "integer", "null", "number", "object", "string"]
        },
        stringArray: {
          type: "array",
          items: { type: "string" },
          uniqueItems: true,
          default: []
        }
      }
    };
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/refs/json-schema-2020-12/index.js
var require_json_schema_2020_12 = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/refs/json-schema-2020-12/index.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    var metaSchema = require_schema();
    var applicator = require_applicator2();
    var unevaluated = require_unevaluated2();
    var content = require_content();
    var core = require_core3();
    var format = require_format_annotation();
    var metadata = require_meta_data();
    var validation = require_validation2();
    var META_SUPPORT_DATA = ["/properties"];
    function addMetaSchema2020($data) {
      ;
      [
        metaSchema,
        applicator,
        unevaluated,
        content,
        core,
        with$data(this, format),
        metadata,
        with$data(this, validation)
      ].forEach((sch) => this.addMetaSchema(sch, void 0, false));
      return this;
      function with$data(ajv3, sch) {
        return $data ? ajv3.$dataMetaSchema(sch, META_SUPPORT_DATA) : sch;
      }
    }
    exports.default = addMetaSchema2020;
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/2020.js
var require__ = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/2020.js"(exports, module) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    exports.MissingRefError = exports.ValidationError = exports.CodeGen = exports.Name = exports.nil = exports.stringify = exports.str = exports._ = exports.KeywordCxt = exports.Ajv2020 = void 0;
    var core_1 = require_core();
    var draft2020_1 = require_draft2020();
    var discriminator_1 = require_discriminator();
    var json_schema_2020_12_1 = require_json_schema_2020_12();
    var META_SCHEMA_ID = "https://json-schema.org/draft/2020-12/schema";
    var Ajv20204 = class extends core_1.default {
      constructor(opts = {}) {
        super({
          ...opts,
          dynamicRef: true,
          next: true,
          unevaluated: true
        });
      }
      _addVocabularies() {
        super._addVocabularies();
        draft2020_1.default.forEach((v) => this.addVocabulary(v));
        if (this.opts.discriminator)
          this.addKeyword(discriminator_1.default);
      }
      _addDefaultMetaSchema() {
        super._addDefaultMetaSchema();
        const { $data, meta } = this.opts;
        if (!meta)
          return;
        json_schema_2020_12_1.default.call(this, $data);
        this.refs["http://json-schema.org/schema"] = META_SCHEMA_ID;
      }
      defaultMeta() {
        return this.opts.defaultMeta = super.defaultMeta() || (this.getSchema(META_SCHEMA_ID) ? META_SCHEMA_ID : void 0);
      }
    };
    exports.Ajv2020 = Ajv20204;
    module.exports = exports = Ajv20204;
    module.exports.Ajv2020 = Ajv20204;
    Object.defineProperty(exports, "__esModule", { value: true });
    exports.default = Ajv20204;
    var validate_1 = require_validate();
    Object.defineProperty(exports, "KeywordCxt", { enumerable: true, get: function() {
      return validate_1.KeywordCxt;
    } });
    var codegen_1 = require_codegen();
    Object.defineProperty(exports, "_", { enumerable: true, get: function() {
      return codegen_1._;
    } });
    Object.defineProperty(exports, "str", { enumerable: true, get: function() {
      return codegen_1.str;
    } });
    Object.defineProperty(exports, "stringify", { enumerable: true, get: function() {
      return codegen_1.stringify;
    } });
    Object.defineProperty(exports, "nil", { enumerable: true, get: function() {
      return codegen_1.nil;
    } });
    Object.defineProperty(exports, "Name", { enumerable: true, get: function() {
      return codegen_1.Name;
    } });
    Object.defineProperty(exports, "CodeGen", { enumerable: true, get: function() {
      return codegen_1.CodeGen;
    } });
    var validation_error_1 = require_validation_error();
    Object.defineProperty(exports, "ValidationError", { enumerable: true, get: function() {
      return validation_error_1.default;
    } });
    var ref_error_1 = require_ref_error();
    Object.defineProperty(exports, "MissingRefError", { enumerable: true, get: function() {
      return ref_error_1.default;
    } });
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv-formats/dist/formats.js
var require_formats = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv-formats/dist/formats.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    exports.formatNames = exports.fastFormats = exports.fullFormats = void 0;
    function fmtDef(validate, compare) {
      return { validate, compare };
    }
    exports.fullFormats = {
      // date: http://tools.ietf.org/html/rfc3339#section-5.6
      date: fmtDef(date, compareDate),
      // date-time: http://tools.ietf.org/html/rfc3339#section-5.6
      time: fmtDef(getTime(true), compareTime),
      "date-time": fmtDef(getDateTime(true), compareDateTime),
      "iso-time": fmtDef(getTime(), compareIsoTime),
      "iso-date-time": fmtDef(getDateTime(), compareIsoDateTime),
      // duration: https://tools.ietf.org/html/rfc3339#appendix-A
      duration: /^P(?!$)((\d+Y)?(\d+M)?(\d+D)?(T(?=\d)(\d+H)?(\d+M)?(\d+S)?)?|(\d+W)?)$/,
      uri,
      "uri-reference": /^(?:[a-z][a-z0-9+\-.]*:)?(?:\/?\/(?:(?:[a-z0-9\-._~!$&'()*+,;=:]|%[0-9a-f]{2})*@)?(?:\[(?:(?:(?:(?:[0-9a-f]{1,4}:){6}|::(?:[0-9a-f]{1,4}:){5}|(?:[0-9a-f]{1,4})?::(?:[0-9a-f]{1,4}:){4}|(?:(?:[0-9a-f]{1,4}:){0,1}[0-9a-f]{1,4})?::(?:[0-9a-f]{1,4}:){3}|(?:(?:[0-9a-f]{1,4}:){0,2}[0-9a-f]{1,4})?::(?:[0-9a-f]{1,4}:){2}|(?:(?:[0-9a-f]{1,4}:){0,3}[0-9a-f]{1,4})?::[0-9a-f]{1,4}:|(?:(?:[0-9a-f]{1,4}:){0,4}[0-9a-f]{1,4})?::)(?:[0-9a-f]{1,4}:[0-9a-f]{1,4}|(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d\d?))|(?:(?:[0-9a-f]{1,4}:){0,5}[0-9a-f]{1,4})?::[0-9a-f]{1,4}|(?:(?:[0-9a-f]{1,4}:){0,6}[0-9a-f]{1,4})?::)|[Vv][0-9a-f]+\.[a-z0-9\-._~!$&'()*+,;=:]+)\]|(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d\d?)|(?:[a-z0-9\-._~!$&'"()*+,;=]|%[0-9a-f]{2})*)(?::\d*)?(?:\/(?:[a-z0-9\-._~!$&'"()*+,;=:@]|%[0-9a-f]{2})*)*|\/(?:(?:[a-z0-9\-._~!$&'"()*+,;=:@]|%[0-9a-f]{2})+(?:\/(?:[a-z0-9\-._~!$&'"()*+,;=:@]|%[0-9a-f]{2})*)*)?|(?:[a-z0-9\-._~!$&'"()*+,;=:@]|%[0-9a-f]{2})+(?:\/(?:[a-z0-9\-._~!$&'"()*+,;=:@]|%[0-9a-f]{2})*)*)?(?:\?(?:[a-z0-9\-._~!$&'"()*+,;=:@/?]|%[0-9a-f]{2})*)?(?:#(?:[a-z0-9\-._~!$&'"()*+,;=:@/?]|%[0-9a-f]{2})*)?$/i,
      // uri-template: https://tools.ietf.org/html/rfc6570
      "uri-template": /^(?:(?:[^\x00-\x20"'<>%\\^`{|}]|%[0-9a-f]{2})|\{[+#./;?&=,!@|]?(?:[a-z0-9_]|%[0-9a-f]{2})+(?::[1-9][0-9]{0,3}|\*)?(?:,(?:[a-z0-9_]|%[0-9a-f]{2})+(?::[1-9][0-9]{0,3}|\*)?)*\})*$/i,
      // For the source: https://gist.github.com/dperini/729294
      // For test cases: https://mathiasbynens.be/demo/url-regex
      url: /^(?:https?|ftp):\/\/(?:\S+(?::\S*)?@)?(?:(?!(?:10|127)(?:\.\d{1,3}){3})(?!(?:169\.254|192\.168)(?:\.\d{1,3}){2})(?!172\.(?:1[6-9]|2\d|3[0-1])(?:\.\d{1,3}){2})(?:[1-9]\d?|1\d\d|2[01]\d|22[0-3])(?:\.(?:1?\d{1,2}|2[0-4]\d|25[0-5])){2}(?:\.(?:[1-9]\d?|1\d\d|2[0-4]\d|25[0-4]))|(?:(?:[a-z0-9\u{00a1}-\u{ffff}]+-)*[a-z0-9\u{00a1}-\u{ffff}]+)(?:\.(?:[a-z0-9\u{00a1}-\u{ffff}]+-)*[a-z0-9\u{00a1}-\u{ffff}]+)*(?:\.(?:[a-z\u{00a1}-\u{ffff}]{2,})))(?::\d{2,5})?(?:\/[^\s]*)?$/iu,
      email: /^[a-z0-9!#$%&'*+/=?^_`{|}~-]+(?:\.[a-z0-9!#$%&'*+/=?^_`{|}~-]+)*@(?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.)+[a-z0-9](?:[a-z0-9-]*[a-z0-9])?$/i,
      hostname: /^(?=.{1,253}\.?$)[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z0-9](?:[-0-9a-z]{0,61}[0-9a-z])?)*\.?$/i,
      // optimized https://www.safaribooksonline.com/library/view/regular-expressions-cookbook/9780596802837/ch07s16.html
      ipv4: /^(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)$/,
      ipv6: /^((([0-9a-f]{1,4}:){7}([0-9a-f]{1,4}|:))|(([0-9a-f]{1,4}:){6}(:[0-9a-f]{1,4}|((25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)(\.(25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)){3})|:))|(([0-9a-f]{1,4}:){5}(((:[0-9a-f]{1,4}){1,2})|:((25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)(\.(25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)){3})|:))|(([0-9a-f]{1,4}:){4}(((:[0-9a-f]{1,4}){1,3})|((:[0-9a-f]{1,4})?:((25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)(\.(25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)){3}))|:))|(([0-9a-f]{1,4}:){3}(((:[0-9a-f]{1,4}){1,4})|((:[0-9a-f]{1,4}){0,2}:((25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)(\.(25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)){3}))|:))|(([0-9a-f]{1,4}:){2}(((:[0-9a-f]{1,4}){1,5})|((:[0-9a-f]{1,4}){0,3}:((25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)(\.(25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)){3}))|:))|(([0-9a-f]{1,4}:){1}(((:[0-9a-f]{1,4}){1,6})|((:[0-9a-f]{1,4}){0,4}:((25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)(\.(25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)){3}))|:))|(:(((:[0-9a-f]{1,4}){1,7})|((:[0-9a-f]{1,4}){0,5}:((25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)(\.(25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)){3}))|:)))$/i,
      regex,
      // uuid: http://tools.ietf.org/html/rfc4122
      uuid: /^(?:urn:uuid:)?[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}$/i,
      // JSON-pointer: https://tools.ietf.org/html/rfc6901
      // uri fragment: https://tools.ietf.org/html/rfc3986#appendix-A
      "json-pointer": /^(?:\/(?:[^~/]|~0|~1)*)*$/,
      "json-pointer-uri-fragment": /^#(?:\/(?:[a-z0-9_\-.!$&'()*+,;:=@]|%[0-9a-f]{2}|~0|~1)*)*$/i,
      // relative JSON-pointer: http://tools.ietf.org/html/draft-luff-relative-json-pointer-00
      "relative-json-pointer": /^(?:0|[1-9][0-9]*)(?:#|(?:\/(?:[^~/]|~0|~1)*)*)$/,
      // the following formats are used by the openapi specification: https://spec.openapis.org/oas/v3.0.0#data-types
      // byte: https://github.com/miguelmota/is-base64
      byte,
      // signed 32 bit integer
      int32: { type: "number", validate: validateInt32 },
      // signed 64 bit integer
      int64: { type: "number", validate: validateInt64 },
      // C-type float
      float: { type: "number", validate: validateNumber },
      // C-type double
      double: { type: "number", validate: validateNumber },
      // hint to the UI to hide input strings
      password: true,
      // unchecked string payload
      binary: true
    };
    exports.fastFormats = {
      ...exports.fullFormats,
      date: fmtDef(/^\d\d\d\d-[0-1]\d-[0-3]\d$/, compareDate),
      time: fmtDef(/^(?:[0-2]\d:[0-5]\d:[0-5]\d|23:59:60)(?:\.\d+)?(?:z|[+-]\d\d(?::?\d\d)?)$/i, compareTime),
      "date-time": fmtDef(/^\d\d\d\d-[0-1]\d-[0-3]\dt(?:[0-2]\d:[0-5]\d:[0-5]\d|23:59:60)(?:\.\d+)?(?:z|[+-]\d\d(?::?\d\d)?)$/i, compareDateTime),
      "iso-time": fmtDef(/^(?:[0-2]\d:[0-5]\d:[0-5]\d|23:59:60)(?:\.\d+)?(?:z|[+-]\d\d(?::?\d\d)?)?$/i, compareIsoTime),
      "iso-date-time": fmtDef(/^\d\d\d\d-[0-1]\d-[0-3]\d[t\s](?:[0-2]\d:[0-5]\d:[0-5]\d|23:59:60)(?:\.\d+)?(?:z|[+-]\d\d(?::?\d\d)?)?$/i, compareIsoDateTime),
      // uri: https://github.com/mafintosh/is-my-json-valid/blob/master/formats.js
      uri: /^(?:[a-z][a-z0-9+\-.]*:)(?:\/?\/)?[^\s]*$/i,
      "uri-reference": /^(?:(?:[a-z][a-z0-9+\-.]*:)?\/?\/)?(?:[^\\\s#][^\s#]*)?(?:#[^\\\s]*)?$/i,
      // email (sources from jsen validator):
      // http://stackoverflow.com/questions/201323/using-a-regular-expression-to-validate-an-email-address#answer-8829363
      // http://www.w3.org/TR/html5/forms.html#valid-e-mail-address (search for 'wilful violation')
      email: /^[a-z0-9.!#$%&'*+/=?^_`{|}~-]+@[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)*$/i
    };
    exports.formatNames = Object.keys(exports.fullFormats);
    function isLeapYear(year) {
      return year % 4 === 0 && (year % 100 !== 0 || year % 400 === 0);
    }
    var DATE = /^(\d\d\d\d)-(\d\d)-(\d\d)$/;
    var DAYS = [0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
    function date(str) {
      const matches = DATE.exec(str);
      if (!matches)
        return false;
      const year = +matches[1];
      const month = +matches[2];
      const day = +matches[3];
      return month >= 1 && month <= 12 && day >= 1 && day <= (month === 2 && isLeapYear(year) ? 29 : DAYS[month]);
    }
    function compareDate(d1, d2) {
      if (!(d1 && d2))
        return void 0;
      if (d1 > d2)
        return 1;
      if (d1 < d2)
        return -1;
      return 0;
    }
    var TIME = /^(\d\d):(\d\d):(\d\d(?:\.\d+)?)(z|([+-])(\d\d)(?::?(\d\d))?)?$/i;
    function getTime(strictTimeZone) {
      return function time(str) {
        const matches = TIME.exec(str);
        if (!matches)
          return false;
        const hr = +matches[1];
        const min = +matches[2];
        const sec = +matches[3];
        const tz = matches[4];
        const tzSign = matches[5] === "-" ? -1 : 1;
        const tzH = +(matches[6] || 0);
        const tzM = +(matches[7] || 0);
        if (tzH > 23 || tzM > 59 || strictTimeZone && !tz)
          return false;
        if (hr <= 23 && min <= 59 && sec < 60)
          return true;
        const utcMin = min - tzM * tzSign;
        const utcHr = hr - tzH * tzSign - (utcMin < 0 ? 1 : 0);
        return (utcHr === 23 || utcHr === -1) && (utcMin === 59 || utcMin === -1) && sec < 61;
      };
    }
    function compareTime(s1, s2) {
      if (!(s1 && s2))
        return void 0;
      const t1 = (/* @__PURE__ */ new Date("2020-01-01T" + s1)).valueOf();
      const t2 = (/* @__PURE__ */ new Date("2020-01-01T" + s2)).valueOf();
      if (!(t1 && t2))
        return void 0;
      return t1 - t2;
    }
    function compareIsoTime(t1, t2) {
      if (!(t1 && t2))
        return void 0;
      const a1 = TIME.exec(t1);
      const a2 = TIME.exec(t2);
      if (!(a1 && a2))
        return void 0;
      t1 = a1[1] + a1[2] + a1[3];
      t2 = a2[1] + a2[2] + a2[3];
      if (t1 > t2)
        return 1;
      if (t1 < t2)
        return -1;
      return 0;
    }
    var DATE_TIME_SEPARATOR = /t|\s/i;
    function getDateTime(strictTimeZone) {
      const time = getTime(strictTimeZone);
      return function date_time(str) {
        const dateTime = str.split(DATE_TIME_SEPARATOR);
        return dateTime.length === 2 && date(dateTime[0]) && time(dateTime[1]);
      };
    }
    function compareDateTime(dt1, dt2) {
      if (!(dt1 && dt2))
        return void 0;
      const d1 = new Date(dt1).valueOf();
      const d2 = new Date(dt2).valueOf();
      if (!(d1 && d2))
        return void 0;
      return d1 - d2;
    }
    function compareIsoDateTime(dt1, dt2) {
      if (!(dt1 && dt2))
        return void 0;
      const [d1, t1] = dt1.split(DATE_TIME_SEPARATOR);
      const [d2, t2] = dt2.split(DATE_TIME_SEPARATOR);
      const res = compareDate(d1, d2);
      if (res === void 0)
        return void 0;
      return res || compareTime(t1, t2);
    }
    var NOT_URI_FRAGMENT = /\/|:/;
    var URI = /^(?:[a-z][a-z0-9+\-.]*:)(?:\/?\/(?:(?:[a-z0-9\-._~!$&'()*+,;=:]|%[0-9a-f]{2})*@)?(?:\[(?:(?:(?:(?:[0-9a-f]{1,4}:){6}|::(?:[0-9a-f]{1,4}:){5}|(?:[0-9a-f]{1,4})?::(?:[0-9a-f]{1,4}:){4}|(?:(?:[0-9a-f]{1,4}:){0,1}[0-9a-f]{1,4})?::(?:[0-9a-f]{1,4}:){3}|(?:(?:[0-9a-f]{1,4}:){0,2}[0-9a-f]{1,4})?::(?:[0-9a-f]{1,4}:){2}|(?:(?:[0-9a-f]{1,4}:){0,3}[0-9a-f]{1,4})?::[0-9a-f]{1,4}:|(?:(?:[0-9a-f]{1,4}:){0,4}[0-9a-f]{1,4})?::)(?:[0-9a-f]{1,4}:[0-9a-f]{1,4}|(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d\d?))|(?:(?:[0-9a-f]{1,4}:){0,5}[0-9a-f]{1,4})?::[0-9a-f]{1,4}|(?:(?:[0-9a-f]{1,4}:){0,6}[0-9a-f]{1,4})?::)|[Vv][0-9a-f]+\.[a-z0-9\-._~!$&'()*+,;=:]+)\]|(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d\d?)|(?:[a-z0-9\-._~!$&'()*+,;=]|%[0-9a-f]{2})*)(?::\d*)?(?:\/(?:[a-z0-9\-._~!$&'()*+,;=:@]|%[0-9a-f]{2})*)*|\/(?:(?:[a-z0-9\-._~!$&'()*+,;=:@]|%[0-9a-f]{2})+(?:\/(?:[a-z0-9\-._~!$&'()*+,;=:@]|%[0-9a-f]{2})*)*)?|(?:[a-z0-9\-._~!$&'()*+,;=:@]|%[0-9a-f]{2})+(?:\/(?:[a-z0-9\-._~!$&'()*+,;=:@]|%[0-9a-f]{2})*)*)(?:\?(?:[a-z0-9\-._~!$&'()*+,;=:@/?]|%[0-9a-f]{2})*)?(?:#(?:[a-z0-9\-._~!$&'()*+,;=:@/?]|%[0-9a-f]{2})*)?$/i;
    function uri(str) {
      return NOT_URI_FRAGMENT.test(str) && URI.test(str);
    }
    var BYTE = /^(?:[A-Za-z0-9+/]{4})*(?:[A-Za-z0-9+/]{2}==|[A-Za-z0-9+/]{3}=)?$/gm;
    function byte(str) {
      BYTE.lastIndex = 0;
      return BYTE.test(str);
    }
    var MIN_INT32 = -(2 ** 31);
    var MAX_INT32 = 2 ** 31 - 1;
    function validateInt32(value) {
      return Number.isInteger(value) && value <= MAX_INT32 && value >= MIN_INT32;
    }
    function validateInt64(value) {
      return Number.isInteger(value);
    }
    function validateNumber() {
      return true;
    }
    var Z_ANCHOR = /[^\\]\\Z/;
    function regex(str) {
      if (Z_ANCHOR.test(str))
        return false;
      try {
        new RegExp(str);
        return true;
      } catch (e) {
        return false;
      }
    }
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/draft7.js
var require_draft7 = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/vocabularies/draft7.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    var core_1 = require_core2();
    var validation_1 = require_validation();
    var applicator_1 = require_applicator();
    var format_1 = require_format2();
    var metadata_1 = require_metadata();
    var draft7Vocabularies = [
      core_1.default,
      validation_1.default,
      (0, applicator_1.default)(),
      format_1.default,
      metadata_1.metadataVocabulary,
      metadata_1.contentVocabulary
    ];
    exports.default = draft7Vocabularies;
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/refs/json-schema-draft-07.json
var require_json_schema_draft_07 = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/refs/json-schema-draft-07.json"(exports, module) {
    module.exports = {
      $schema: "http://json-schema.org/draft-07/schema#",
      $id: "http://json-schema.org/draft-07/schema#",
      title: "Core schema meta-schema",
      definitions: {
        schemaArray: {
          type: "array",
          minItems: 1,
          items: { $ref: "#" }
        },
        nonNegativeInteger: {
          type: "integer",
          minimum: 0
        },
        nonNegativeIntegerDefault0: {
          allOf: [{ $ref: "#/definitions/nonNegativeInteger" }, { default: 0 }]
        },
        simpleTypes: {
          enum: ["array", "boolean", "integer", "null", "number", "object", "string"]
        },
        stringArray: {
          type: "array",
          items: { type: "string" },
          uniqueItems: true,
          default: []
        }
      },
      type: ["object", "boolean"],
      properties: {
        $id: {
          type: "string",
          format: "uri-reference"
        },
        $schema: {
          type: "string",
          format: "uri"
        },
        $ref: {
          type: "string",
          format: "uri-reference"
        },
        $comment: {
          type: "string"
        },
        title: {
          type: "string"
        },
        description: {
          type: "string"
        },
        default: true,
        readOnly: {
          type: "boolean",
          default: false
        },
        examples: {
          type: "array",
          items: true
        },
        multipleOf: {
          type: "number",
          exclusiveMinimum: 0
        },
        maximum: {
          type: "number"
        },
        exclusiveMaximum: {
          type: "number"
        },
        minimum: {
          type: "number"
        },
        exclusiveMinimum: {
          type: "number"
        },
        maxLength: { $ref: "#/definitions/nonNegativeInteger" },
        minLength: { $ref: "#/definitions/nonNegativeIntegerDefault0" },
        pattern: {
          type: "string",
          format: "regex"
        },
        additionalItems: { $ref: "#" },
        items: {
          anyOf: [{ $ref: "#" }, { $ref: "#/definitions/schemaArray" }],
          default: true
        },
        maxItems: { $ref: "#/definitions/nonNegativeInteger" },
        minItems: { $ref: "#/definitions/nonNegativeIntegerDefault0" },
        uniqueItems: {
          type: "boolean",
          default: false
        },
        contains: { $ref: "#" },
        maxProperties: { $ref: "#/definitions/nonNegativeInteger" },
        minProperties: { $ref: "#/definitions/nonNegativeIntegerDefault0" },
        required: { $ref: "#/definitions/stringArray" },
        additionalProperties: { $ref: "#" },
        definitions: {
          type: "object",
          additionalProperties: { $ref: "#" },
          default: {}
        },
        properties: {
          type: "object",
          additionalProperties: { $ref: "#" },
          default: {}
        },
        patternProperties: {
          type: "object",
          additionalProperties: { $ref: "#" },
          propertyNames: { format: "regex" },
          default: {}
        },
        dependencies: {
          type: "object",
          additionalProperties: {
            anyOf: [{ $ref: "#" }, { $ref: "#/definitions/stringArray" }]
          }
        },
        propertyNames: { $ref: "#" },
        const: true,
        enum: {
          type: "array",
          items: true,
          minItems: 1,
          uniqueItems: true
        },
        type: {
          anyOf: [
            { $ref: "#/definitions/simpleTypes" },
            {
              type: "array",
              items: { $ref: "#/definitions/simpleTypes" },
              minItems: 1,
              uniqueItems: true
            }
          ]
        },
        format: { type: "string" },
        contentMediaType: { type: "string" },
        contentEncoding: { type: "string" },
        if: { $ref: "#" },
        then: { $ref: "#" },
        else: { $ref: "#" },
        allOf: { $ref: "#/definitions/schemaArray" },
        anyOf: { $ref: "#/definitions/schemaArray" },
        oneOf: { $ref: "#/definitions/schemaArray" },
        not: { $ref: "#" }
      },
      default: true
    };
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/ajv.js
var require_ajv = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv/dist/ajv.js"(exports, module) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    exports.MissingRefError = exports.ValidationError = exports.CodeGen = exports.Name = exports.nil = exports.stringify = exports.str = exports._ = exports.KeywordCxt = exports.Ajv = void 0;
    var core_1 = require_core();
    var draft7_1 = require_draft7();
    var discriminator_1 = require_discriminator();
    var draft7MetaSchema = require_json_schema_draft_07();
    var META_SUPPORT_DATA = ["/properties"];
    var META_SCHEMA_ID = "http://json-schema.org/draft-07/schema";
    var Ajv = class extends core_1.default {
      _addVocabularies() {
        super._addVocabularies();
        draft7_1.default.forEach((v) => this.addVocabulary(v));
        if (this.opts.discriminator)
          this.addKeyword(discriminator_1.default);
      }
      _addDefaultMetaSchema() {
        super._addDefaultMetaSchema();
        if (!this.opts.meta)
          return;
        const metaSchema = this.opts.$data ? this.$dataMetaSchema(draft7MetaSchema, META_SUPPORT_DATA) : draft7MetaSchema;
        this.addMetaSchema(metaSchema, META_SCHEMA_ID, false);
        this.refs["http://json-schema.org/schema"] = META_SCHEMA_ID;
      }
      defaultMeta() {
        return this.opts.defaultMeta = super.defaultMeta() || (this.getSchema(META_SCHEMA_ID) ? META_SCHEMA_ID : void 0);
      }
    };
    exports.Ajv = Ajv;
    module.exports = exports = Ajv;
    module.exports.Ajv = Ajv;
    Object.defineProperty(exports, "__esModule", { value: true });
    exports.default = Ajv;
    var validate_1 = require_validate();
    Object.defineProperty(exports, "KeywordCxt", { enumerable: true, get: function() {
      return validate_1.KeywordCxt;
    } });
    var codegen_1 = require_codegen();
    Object.defineProperty(exports, "_", { enumerable: true, get: function() {
      return codegen_1._;
    } });
    Object.defineProperty(exports, "str", { enumerable: true, get: function() {
      return codegen_1.str;
    } });
    Object.defineProperty(exports, "stringify", { enumerable: true, get: function() {
      return codegen_1.stringify;
    } });
    Object.defineProperty(exports, "nil", { enumerable: true, get: function() {
      return codegen_1.nil;
    } });
    Object.defineProperty(exports, "Name", { enumerable: true, get: function() {
      return codegen_1.Name;
    } });
    Object.defineProperty(exports, "CodeGen", { enumerable: true, get: function() {
      return codegen_1.CodeGen;
    } });
    var validation_error_1 = require_validation_error();
    Object.defineProperty(exports, "ValidationError", { enumerable: true, get: function() {
      return validation_error_1.default;
    } });
    var ref_error_1 = require_ref_error();
    Object.defineProperty(exports, "MissingRefError", { enumerable: true, get: function() {
      return ref_error_1.default;
    } });
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv-formats/dist/limit.js
var require_limit = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv-formats/dist/limit.js"(exports) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    exports.formatLimitDefinition = void 0;
    var ajv_1 = require_ajv();
    var codegen_1 = require_codegen();
    var ops = codegen_1.operators;
    var KWDs = {
      formatMaximum: { okStr: "<=", ok: ops.LTE, fail: ops.GT },
      formatMinimum: { okStr: ">=", ok: ops.GTE, fail: ops.LT },
      formatExclusiveMaximum: { okStr: "<", ok: ops.LT, fail: ops.GTE },
      formatExclusiveMinimum: { okStr: ">", ok: ops.GT, fail: ops.LTE }
    };
    var error = {
      message: ({ keyword, schemaCode }) => (0, codegen_1.str)`should be ${KWDs[keyword].okStr} ${schemaCode}`,
      params: ({ keyword, schemaCode }) => (0, codegen_1._)`{comparison: ${KWDs[keyword].okStr}, limit: ${schemaCode}}`
    };
    exports.formatLimitDefinition = {
      keyword: Object.keys(KWDs),
      type: "string",
      schemaType: "string",
      $data: true,
      error,
      code(cxt) {
        const { gen, data, schemaCode, keyword, it } = cxt;
        const { opts, self } = it;
        if (!opts.validateFormats)
          return;
        const fCxt = new ajv_1.KeywordCxt(it, self.RULES.all.format.definition, "format");
        if (fCxt.$data)
          validate$DataFormat();
        else
          validateFormat();
        function validate$DataFormat() {
          const fmts = gen.scopeValue("formats", {
            ref: self.formats,
            code: opts.code.formats
          });
          const fmt2 = gen.const("fmt", (0, codegen_1._)`${fmts}[${fCxt.schemaCode}]`);
          cxt.fail$data((0, codegen_1.or)((0, codegen_1._)`typeof ${fmt2} != "object"`, (0, codegen_1._)`${fmt2} instanceof RegExp`, (0, codegen_1._)`typeof ${fmt2}.compare != "function"`, compareCode(fmt2)));
        }
        function validateFormat() {
          const format = fCxt.schema;
          const fmtDef = self.formats[format];
          if (!fmtDef || fmtDef === true)
            return;
          if (typeof fmtDef != "object" || fmtDef instanceof RegExp || typeof fmtDef.compare != "function") {
            throw new Error(`"${keyword}": format "${format}" does not define "compare" function`);
          }
          const fmt2 = gen.scopeValue("formats", {
            key: format,
            ref: fmtDef,
            code: opts.code.formats ? (0, codegen_1._)`${opts.code.formats}${(0, codegen_1.getProperty)(format)}` : void 0
          });
          cxt.fail$data(compareCode(fmt2));
        }
        function compareCode(fmt2) {
          return (0, codegen_1._)`${fmt2}.compare(${data}, ${schemaCode}) ${KWDs[keyword].fail} 0`;
        }
      },
      dependencies: ["format"]
    };
    var formatLimitPlugin = (ajv3) => {
      ajv3.addKeyword(exports.formatLimitDefinition);
      return ajv3;
    };
    exports.default = formatLimitPlugin;
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv-formats/dist/index.js
var require_dist = __commonJS({
  "../../usr/local/lib/node_modules/@iskra/apps/node_modules/ajv-formats/dist/index.js"(exports, module) {
    "use strict";
    Object.defineProperty(exports, "__esModule", { value: true });
    var formats_1 = require_formats();
    var limit_1 = require_limit();
    var codegen_1 = require_codegen();
    var fullName = new codegen_1.Name("fullFormats");
    var fastName = new codegen_1.Name("fastFormats");
    var formatsPlugin = (ajv3, opts = { keywords: true }) => {
      if (Array.isArray(opts)) {
        addFormats2(ajv3, opts, formats_1.fullFormats, fullName);
        return ajv3;
      }
      const [formats, exportName] = opts.mode === "fast" ? [formats_1.fastFormats, fastName] : [formats_1.fullFormats, fullName];
      const list = opts.formats || formats_1.formatNames;
      addFormats2(ajv3, list, formats, exportName);
      if (opts.keywords)
        (0, limit_1.default)(ajv3);
      return ajv3;
    };
    formatsPlugin.get = (name, mode = "full") => {
      const formats = mode === "fast" ? formats_1.fastFormats : formats_1.fullFormats;
      const f = formats[name];
      if (!f)
        throw new Error(`Unknown format "${name}"`);
      return f;
    };
    function addFormats2(ajv3, list, fs, exportName) {
      var _a;
      var _b;
      (_a = (_b = ajv3.opts.code).formats) !== null && _a !== void 0 ? _a : _b.formats = (0, codegen_1._)`require("ajv-formats/dist/formats").${exportName}`;
      for (const f of list)
        ajv3.addFormat(f, fs[f]);
    }
    module.exports = exports = formatsPlugin;
    Object.defineProperty(exports, "__esModule", { value: true });
    exports.default = formatsPlugin;
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/@hono/node-server/dist/constants-BLSFu_RU.mjs
var X_ALREADY_SENT = "x-hono-already-sent";

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/@hono/node-server/dist/index.mjs
import { STATUS_CODES, ServerResponse, createServer } from "node:http";
import { Http2ServerRequest, constants } from "node:http2";
import { Readable } from "node:stream";

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/hono/dist/helper/websocket/index.js
var defineWebSocketHelper = (handler) => {
  return ((...args) => {
    if (typeof args[0] === "function") {
      const [createEvents, options] = args;
      return async function upgradeWebSocket2(c, next) {
        const result = await handler(c, await createEvents(c), options);
        if (result) return result;
        await next();
      };
    } else {
      const [c, events, options] = args;
      return (async () => {
        const upgraded = await handler(c, events, options);
        if (!upgraded) throw new Error("Failed to upgrade WebSocket");
        return upgraded;
      })();
    }
  });
};

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/@hono/node-server/dist/index.mjs
var RequestError = class extends Error {
  constructor(message, options) {
    super(message, options);
    this.name = "RequestError";
  }
};
var nonJoinedHeaders = /* @__PURE__ */ new Set([
  "age",
  "authorization",
  "content-length",
  "content-type",
  "etag",
  "expires",
  "from",
  "host",
  "if-modified-since",
  "if-unmodified-since",
  "last-modified",
  "location",
  "max-forwards",
  "proxy-authorization",
  "referer",
  "retry-after",
  "server",
  "user-agent"
]);
var validHeaderName = /^[!#$%&'*+\-.^_`|~\dA-Za-z]+$/;
var isHttpWhitespace = (code) => code === 9 || code === 10 || code === 13 || code === 32;
var normalizeHeaderValue = (value) => {
  if (!isHttpWhitespace(value.charCodeAt(0)) && !isHttpWhitespace(value.charCodeAt(value.length - 1))) return value;
  let start = 0;
  let end = value.length;
  while (start < end && isHttpWhitespace(value.charCodeAt(start))) start++;
  while (end > start && isHttpWhitespace(value.charCodeAt(end - 1))) end--;
  return value.slice(start, end);
};
var forbiddenHeaderValue = /[\0\r\n]/;
var GlobalHeaders = globalThis.Headers;
var materializeHeaders = (rawHeaders, HeadersCtor = GlobalHeaders) => {
  const headers = new HeadersCtor();
  for (let i = 0; i < rawHeaders.length; i += 2) {
    const name = rawHeaders[i];
    if (!name.startsWith(":")) headers.append(name, rawHeaders[i + 1]);
  }
  return headers;
};
var RequestHeaders = class {
  #incoming;
  #rawHeaders;
  #headers;
  #invalidValue;
  constructor(incoming) {
    this.#incoming = incoming;
    if (incoming instanceof Http2ServerRequest) this.#rawHeaders = incoming.rawHeaders.slice();
  }
  get #lazyRawHeaders() {
    return this.#rawHeaders ??= this.#incoming.rawHeaders.slice();
  }
  get #native() {
    if (!this.#headers) {
      this.#headers = materializeHeaders(this.#lazyRawHeaders);
      this.#rawHeaders = void 0;
    }
    return this.#headers;
  }
  #normalizedName(name) {
    if (typeof name !== "string") return;
    if (!validHeaderName.test(name)) throw new TypeError(`Invalid header name: ${name}`);
    return name.toLowerCase();
  }
  #lookupHttp1(lowerName) {
    const headers = this.#incoming instanceof Http2ServerRequest ? void 0 : this.#incoming.headers;
    if (!headers || nonJoinedHeaders.has(lowerName) || lowerName === "set-cookie" || lowerName === "__proto__") return;
    if (!Object.hasOwn(headers, lowerName)) return null;
    const rawValue = headers[lowerName];
    if (typeof rawValue === "string") {
      const value = normalizeHeaderValue(rawValue);
      return forbiddenHeaderValue.test(value) ? void 0 : value;
    }
  }
  #lookup(rawHeaders, lowerName) {
    const separator = lowerName === "cookie" ? "; " : ", ";
    let value = null;
    for (let i = 0; i < rawHeaders.length; i += 2) {
      const rawName = rawHeaders[i];
      if (rawName.length === lowerName.length && rawName.toLowerCase() === lowerName) {
        const rawValue = normalizeHeaderValue(rawHeaders[i + 1]);
        if (forbiddenHeaderValue.test(rawValue)) {
          this.#invalidValue = true;
          return;
        }
        value = value === null ? rawValue : value + separator + rawValue;
      }
    }
    return value;
  }
  append(name, value) {
    this.#native.append(name, value);
  }
  delete(name) {
    this.#native.delete(name);
  }
  get(name) {
    const lowerName = this.#normalizedName(name);
    if (lowerName && !this.#headers && !this.#invalidValue) {
      const http1Value = this.#lookupHttp1(lowerName);
      if (http1Value !== void 0) return http1Value;
      const value = this.#lookup(this.#lazyRawHeaders, lowerName);
      if (value !== void 0) return value;
    }
    return this.#native.get(name);
  }
  has(name) {
    const lowerName = this.#normalizedName(name);
    if (lowerName && !this.#headers && !this.#invalidValue) {
      const http1Value = this.#lookupHttp1(lowerName);
      if (http1Value !== void 0) return http1Value !== null;
      const value = this.#lookup(this.#lazyRawHeaders, lowerName);
      if (value !== void 0) return value !== null;
    }
    return this.#native.has(name);
  }
  set(name, value) {
    this.#native.set(name, value);
  }
  getSetCookie() {
    return this.#native.getSetCookie();
  }
  keys() {
    return this.#native.keys();
  }
  values() {
    return this.#native.values();
  }
  entries() {
    return this.#native.entries();
  }
  forEach(callback, thisArg) {
    this.#native.forEach((value, key) => {
      callback.call(thisArg, value, key, this);
    });
  }
  [Symbol.iterator]() {
    return this.entries();
  }
};
Object.defineProperty(RequestHeaders.prototype, /* @__PURE__ */ Symbol.for("nodejs.util.inspect.custom"), { value: function(depth, options, inspectFn) {
  return `Headers (lightweight) ${inspectFn(Object.fromEntries(this), {
    ...options,
    depth: depth == null ? null : depth - 1
  })}`;
} });
Object.setPrototypeOf(RequestHeaders.prototype, GlobalHeaders.prototype);
var newHeadersFromIncoming = (incoming) => globalThis.Headers === GlobalHeaders ? new RequestHeaders(incoming) : materializeHeaders(incoming.rawHeaders, globalThis.Headers);
var reValidRequestUrl = /^\/[!#$&-;=?-\[\]_a-z~]*$/;
var reDotSegment = /\/\.\.?(?:[/?#]|$)/;
var reValidHost = /^[a-z0-9._-]+(?::(?:[1-5]\d{3,4}|[6-9]\d{3}))?$/;
var validateRequestTarget = (target) => {
  const backslash = target.indexOf("\\");
  if (backslash !== -1) {
    const query = target.indexOf("?");
    if (query === -1 || backslash < query) throw new RequestError("Backslash in request path");
  }
};
var buildUrl = (scheme, host, incomingUrl) => {
  const url = `${scheme}://${host}${incomingUrl}`;
  if (!reValidHost.test(host)) {
    validateRequestTarget(incomingUrl);
    const urlObj = new URL(url);
    if (urlObj.hostname.length !== host.length && urlObj.hostname !== (host.includes(":") ? host.replace(/:\d+$/, "") : host).toLowerCase()) throw new RequestError("Invalid host header");
    return urlObj.href;
  } else if (incomingUrl.length === 0) return url + "/";
  else {
    if (incomingUrl.charCodeAt(0) !== 47) throw new RequestError("Invalid URL");
    if (!reValidRequestUrl.test(incomingUrl) || reDotSegment.test(incomingUrl)) {
      validateRequestTarget(incomingUrl);
      return new URL(url).href;
    }
    return url;
  }
};
var toRequestError = (e) => {
  if (e instanceof RequestError) return e;
  return new RequestError(e.message, { cause: e });
};
var GlobalRequest = global.Request;
var Request$1 = class extends GlobalRequest {
  constructor(input, options) {
    if (typeof input === "object" && getRequestCache in input) {
      const hasReplacementBody = options !== void 0 && "body" in options && options.body != null;
      if (input[bodyConsumedDirectlyKey] && !hasReplacementBody) throw new TypeError("Cannot construct a Request with a Request object that has already been used.");
      input = input[getRequestCache]();
    }
    if (typeof options?.body?.getReader !== "undefined") options.duplex ??= "half";
    super(input, options);
  }
};
var wrapBodyStream = /* @__PURE__ */ Symbol("wrapBodyStream");
var byteExactEncodings = /* @__PURE__ */ new Set([
  "latin1",
  "binary",
  "hex",
  "base64",
  "base64url"
]);
var isByteExactEncoding = (encoding) => encoding === null || byteExactEncodings.has(encoding);
var bodyBufferedBeforeDisconnectKey = /* @__PURE__ */ Symbol("bodyBufferedBeforeDisconnect");
var bodyBufferedLengthBeforeDisconnectKey = /* @__PURE__ */ Symbol("bodyBufferedLengthBeforeDisconnect");
var toBufferChunk = (chunk, encoding) => Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk, encoding ?? "utf8");
var isRecoverableDisconnectedIncoming = (incoming) => !(incoming instanceof Http2ServerRequest) && !!incoming.complete && !!incoming.readableAborted && typeof incoming.read === "function" && isByteExactEncoding(incoming.readableEncoding);
var recordBodyBufferedBeforeDisconnect = (incoming) => {
  if (incoming.readableDidRead || !isRecoverableDisconnectedIncoming(incoming)) return;
  const incomingWithRecovery = incoming;
  incomingWithRecovery[bodyBufferedLengthBeforeDisconnectKey] ??= incoming.readableLength;
};
var readBodyBufferedBeforeDisconnect = (incoming, chunks) => {
  if (incoming.readableDidRead && !chunks || !isRecoverableDisconnectedIncoming(incoming)) return;
  const incomingWithRecovery = incoming;
  if (incomingWithRecovery[bodyBufferedBeforeDisconnectKey] !== void 0) return incomingWithRecovery[bodyBufferedBeforeDisconnectKey];
  let result;
  const errored = incoming.errored;
  if (errored && errored.code !== "ECONNRESET") result = errored;
  else if (incomingWithRecovery[bodyBufferedLengthBeforeDisconnectKey] !== void 0 && incoming.readableLength !== incomingWithRecovery[bodyBufferedLengthBeforeDisconnectKey]) result = newBodyUnusableError();
  else {
    const bodyChunks = chunks ?? [];
    const chunk = incoming.read();
    if (chunk !== null) bodyChunks.push(toBufferChunk(chunk, incoming.readableEncoding));
    const buffer = bodyChunks.length === 1 ? bodyChunks[0] : Buffer.concat(bodyChunks);
    result = buffer;
    const contentLength = incoming.headers["content-length"];
    if (typeof contentLength === "string" && /^\d+$/.test(contentLength)) {
      const expectedLength = Number(contentLength);
      if (Number.isSafeInteger(expectedLength) && buffer.length !== expectedLength) result = newBodyUnusableError();
    }
  }
  incomingWithRecovery[bodyBufferedBeforeDisconnectKey] = result;
  return result;
};
var enqueueBufferedBody = (controller, buffered) => {
  if (buffered instanceof Error) {
    controller.error(buffered);
    return;
  }
  if (buffered.length > 0) controller.enqueue(buffered);
  controller.close();
};
var newRequestFromIncoming = (method, url, headers, incoming, abortController) => {
  const init = {
    method,
    headers,
    signal: abortController.signal
  };
  if (method === "TRACE") {
    init.method = "GET";
    const req = new Request$1(url, init);
    Object.defineProperty(req, "method", { get() {
      return "TRACE";
    } });
    return req;
  }
  if (!(method === "GET" || method === "HEAD")) if ("rawBody" in incoming && incoming.rawBody instanceof Buffer) init.body = new ReadableStream({ start(controller) {
    controller.enqueue(incoming.rawBody);
    controller.close();
  } });
  else if (incoming[wrapBodyStream]) {
    let reader;
    init.body = new ReadableStream({ async pull(controller) {
      try {
        if (!reader) {
          const buffered = readBodyBufferedBeforeDisconnect(incoming);
          if (buffered !== void 0) {
            enqueueBufferedBody(controller, buffered);
            return;
          }
        }
        reader ||= Readable.toWeb(incoming).getReader();
        const { done, value } = await reader.read();
        if (done) controller.close();
        else controller.enqueue(value);
      } catch (error) {
        controller.error(error);
      }
    } });
  } else {
    const buffered = readBodyBufferedBeforeDisconnect(incoming);
    if (buffered !== void 0) init.body = new ReadableStream({ start(controller) {
      enqueueBufferedBody(controller, buffered);
    } });
    else init.body = Readable.toWeb(incoming);
  }
  return new Request$1(url, init);
};
var getRequestCache = /* @__PURE__ */ Symbol("getRequestCache");
var requestCache = /* @__PURE__ */ Symbol("requestCache");
var incomingKey = /* @__PURE__ */ Symbol("incomingKey");
var urlKey = /* @__PURE__ */ Symbol("urlKey");
var methodKey = /* @__PURE__ */ Symbol("methodKey");
var headersKey = /* @__PURE__ */ Symbol("headersKey");
var abortControllerKey = /* @__PURE__ */ Symbol("abortControllerKey");
var getAbortController = /* @__PURE__ */ Symbol("getAbortController");
var abortRequest = /* @__PURE__ */ Symbol("abortRequest");
var bodyBufferKey = /* @__PURE__ */ Symbol("bodyBuffer");
var bodyReadPromiseKey = /* @__PURE__ */ Symbol("bodyReadPromise");
var bodyConsumedDirectlyKey = /* @__PURE__ */ Symbol("bodyConsumedDirectly");
var bodyLockReaderKey = /* @__PURE__ */ Symbol("bodyLockReader");
var abortReasonKey = /* @__PURE__ */ Symbol("abortReason");
var newBodyUnusableError = () => {
  return /* @__PURE__ */ new TypeError("Body is unusable");
};
var rejectBodyUnusable = () => {
  return Promise.reject(newBodyUnusableError());
};
var textDecoder = new TextDecoder();
var consumeBodyDirectOnce = (request) => {
  if (request[bodyConsumedDirectlyKey]) return rejectBodyUnusable();
  request[bodyConsumedDirectlyKey] = true;
};
var toArrayBuffer = (buf) => {
  return buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
};
var contentType = (request) => {
  return (request[headersKey] ||= newHeadersFromIncoming(request[incomingKey])).get("content-type") || "";
};
var methodTokenRegExp = /^[!#$%&'*+\-.^_`|~0-9A-Za-z]+$/;
var normalizeIncomingMethod = (method) => {
  if (typeof method !== "string" || method.length === 0) return "GET";
  switch (method) {
    case "DELETE":
    case "GET":
    case "HEAD":
    case "OPTIONS":
    case "PATCH":
    case "POST":
    case "PUT":
    case "QUERY":
      return method;
  }
  const upper = method.toUpperCase();
  switch (upper) {
    case "DELETE":
    case "GET":
    case "HEAD":
    case "OPTIONS":
    case "POST":
    case "PUT":
      return upper;
    default:
      return method;
  }
};
var validateDirectReadMethod = (method) => {
  if (!methodTokenRegExp.test(method)) return /* @__PURE__ */ new TypeError(`'${method}' is not a valid HTTP method.`);
  const normalized = method.toUpperCase();
  if (normalized === "CONNECT" || normalized === "TRACK" || normalized === "TRACE" && method !== "TRACE") return /* @__PURE__ */ new TypeError(`'${method}' HTTP method is unsupported.`);
};
var readBodyWithFastPath = (request, method, fromBuffer) => {
  if (request[bodyConsumedDirectlyKey]) return rejectBodyUnusable();
  const methodName = request.method;
  if (methodName === "GET" || methodName === "HEAD") return request[getRequestCache]()[method]();
  const methodValidationError = validateDirectReadMethod(methodName);
  if (methodValidationError) return Promise.reject(methodValidationError);
  if (request[requestCache]) {
    if (methodName !== "TRACE") return request[requestCache][method]();
  }
  const alreadyUsedError = consumeBodyDirectOnce(request);
  if (alreadyUsedError) return alreadyUsedError;
  const raw2 = readRawBodyIfAvailable(request);
  if (raw2) {
    const result = Promise.resolve(fromBuffer(raw2, request));
    request[bodyBufferKey] = void 0;
    return result;
  }
  return readBodyDirect(request).then((buf) => {
    const result = fromBuffer(buf, request);
    request[bodyBufferKey] = void 0;
    return result;
  });
};
var readRawBodyIfAvailable = (request) => {
  const incoming = request[incomingKey];
  if ("rawBody" in incoming && incoming.rawBody instanceof Buffer) return incoming.rawBody;
};
var normalizeAbortError = (request, incoming) => {
  if (incoming.errored) return incoming.errored;
  const reason = request[abortReasonKey];
  if (reason !== void 0) return reason instanceof Error ? reason : new Error(String(reason));
  return /* @__PURE__ */ new Error("Client connection prematurely closed.");
};
var readBodyDirect = (request) => {
  if (request[bodyBufferKey]) return Promise.resolve(request[bodyBufferKey]);
  if (request[bodyReadPromiseKey]) return request[bodyReadPromiseKey];
  const incoming = request[incomingKey];
  if (incoming.readableDidRead) return rejectBodyUnusable();
  const buffered = readBodyBufferedBeforeDisconnect(incoming);
  if (buffered !== void 0) {
    if (buffered instanceof Error) return Promise.reject(buffered);
    request[bodyBufferKey] = buffered;
    return Promise.resolve(buffered);
  }
  const promise = new Promise((resolve2, reject) => {
    const chunks = [];
    let settled = false;
    const finish = (callback) => {
      if (settled) return;
      settled = true;
      cleanup();
      callback();
    };
    const recoverCompleteBodyAfterDisconnect = (error) => {
      const streamError = incoming.errored ?? error;
      if (!isRecoverableDisconnectedIncoming(incoming) || streamError && streamError.code !== "ECONNRESET") return false;
      finish(() => {
        const recovered = readBodyBufferedBeforeDisconnect(incoming, chunks);
        if (recovered instanceof Error) reject(recovered);
        else if (recovered === void 0) reject(error ?? normalizeAbortError(request, incoming));
        else {
          request[bodyBufferKey] = recovered;
          resolve2(recovered);
        }
      });
      return true;
    };
    const onData = (chunk) => {
      chunks.push(toBufferChunk(chunk, incoming.readableEncoding));
    };
    const onEnd = () => {
      finish(() => {
        const buffer = chunks.length === 1 ? chunks[0] : Buffer.concat(chunks);
        request[bodyBufferKey] = buffer;
        resolve2(buffer);
      });
    };
    const onError = (error) => {
      if (recoverCompleteBodyAfterDisconnect(error)) return;
      finish(() => {
        reject(error);
      });
    };
    const onClose = () => {
      if (incoming.readableEnded) {
        onEnd();
        return;
      }
      if (recoverCompleteBodyAfterDisconnect()) return;
      finish(() => {
        reject(normalizeAbortError(request, incoming));
      });
    };
    const cleanup = () => {
      incoming.off("data", onData);
      incoming.off("end", onEnd);
      incoming.off("error", onError);
      incoming.off("close", onClose);
      request[bodyReadPromiseKey] = void 0;
    };
    incoming.on("data", onData);
    incoming.on("end", onEnd);
    incoming.on("error", onError);
    incoming.on("close", onClose);
    queueMicrotask(() => {
      if (settled) return;
      if (incoming.readableEnded) onEnd();
      else if (incoming.errored) onError(incoming.errored);
      else if (incoming.destroyed) onClose();
    });
  });
  request[bodyReadPromiseKey] = promise;
  return promise;
};
var requestPrototype = {
  get method() {
    return this[methodKey];
  },
  get url() {
    return this[urlKey];
  },
  get headers() {
    return this[headersKey] ||= newHeadersFromIncoming(this[incomingKey]);
  },
  [abortRequest](reason) {
    if (this[abortReasonKey] === void 0) this[abortReasonKey] = reason;
    const abortController = this[abortControllerKey];
    if (abortController && !abortController.signal.aborted) abortController.abort(reason);
  },
  [getAbortController]() {
    this[abortControllerKey] ||= new AbortController();
    if (this[abortReasonKey] !== void 0 && !this[abortControllerKey].signal.aborted) this[abortControllerKey].abort(this[abortReasonKey]);
    return this[abortControllerKey];
  },
  [getRequestCache]() {
    const abortController = this[getAbortController]();
    if (this[requestCache]) return this[requestCache];
    const method = this.method;
    if (this[bodyConsumedDirectlyKey] && !(method === "GET" || method === "HEAD")) {
      this[bodyBufferKey] = void 0;
      const init = {
        method: method === "TRACE" ? "GET" : method,
        headers: this.headers,
        signal: abortController.signal
      };
      if (method !== "TRACE") {
        init.body = new ReadableStream({ start(c) {
          c.close();
        } });
        init.duplex = "half";
      }
      const req = new Request$1(this[urlKey], init);
      if (method === "TRACE") Object.defineProperty(req, "method", { get() {
        return "TRACE";
      } });
      return this[requestCache] = req;
    }
    return this[requestCache] = newRequestFromIncoming(this.method, this[urlKey], this.headers, this[incomingKey], abortController);
  },
  get body() {
    if (!this[bodyConsumedDirectlyKey]) return this[getRequestCache]().body;
    const request = this[getRequestCache]();
    if (!this[bodyLockReaderKey] && request.body) this[bodyLockReaderKey] = request.body.getReader();
    return request.body;
  },
  get bodyUsed() {
    if (this[bodyConsumedDirectlyKey]) return true;
    if (this[requestCache]) return this[requestCache].bodyUsed;
    return false;
  }
};
Object.defineProperty(requestPrototype, "signal", { get() {
  return this[getAbortController]().signal;
} });
[
  "cache",
  "credentials",
  "destination",
  "integrity",
  "mode",
  "redirect",
  "referrer",
  "referrerPolicy",
  "keepalive"
].forEach((k) => {
  Object.defineProperty(requestPrototype, k, { get() {
    return this[getRequestCache]()[k];
  } });
});
["clone", "formData"].forEach((k) => {
  Object.defineProperty(requestPrototype, k, { value: function() {
    if (this[bodyConsumedDirectlyKey]) {
      if (k === "clone") throw newBodyUnusableError();
      return rejectBodyUnusable();
    }
    return this[getRequestCache]()[k]();
  } });
});
Object.defineProperty(requestPrototype, "text", { value: function() {
  return readBodyWithFastPath(this, "text", (buf) => textDecoder.decode(buf));
} });
Object.defineProperty(requestPrototype, "arrayBuffer", { value: function() {
  return readBodyWithFastPath(this, "arrayBuffer", (buf) => toArrayBuffer(buf));
} });
Object.defineProperty(requestPrototype, "blob", { value: function() {
  return readBodyWithFastPath(this, "blob", (buf, request) => {
    const type = contentType(request);
    const init = type ? { headers: { "content-type": type } } : void 0;
    return new Response(buf, init).blob();
  });
} });
Object.defineProperty(requestPrototype, "json", { value: function() {
  if (this[bodyConsumedDirectlyKey]) return rejectBodyUnusable();
  return this.text().then(JSON.parse);
} });
Object.defineProperty(requestPrototype, /* @__PURE__ */ Symbol.for("nodejs.util.inspect.custom"), { value: function(depth, options, inspectFn) {
  return `Request (lightweight) ${inspectFn({
    method: this.method,
    url: this.url,
    headers: this.headers,
    nativeRequest: this[requestCache]
  }, {
    ...options,
    depth: depth == null ? null : depth - 1
  })}`;
} });
Object.setPrototypeOf(requestPrototype, Request$1.prototype);
var newRequest = (incoming, defaultHostname) => {
  const req = Object.create(requestPrototype);
  req[incomingKey] = incoming;
  req[methodKey] = normalizeIncomingMethod(incoming.method);
  const incomingUrl = incoming.url || "";
  if (incomingUrl[0] !== "/" && (incomingUrl.startsWith("http://") || incomingUrl.startsWith("https://"))) {
    if (incoming instanceof Http2ServerRequest) throw new RequestError("Absolute URL for :path is not allowed in HTTP/2");
    try {
      validateRequestTarget(incomingUrl);
      req[urlKey] = new URL(incomingUrl).href;
    } catch (e) {
      throw new RequestError("Invalid absolute URL", { cause: e });
    }
    return req;
  }
  const host = (incoming instanceof Http2ServerRequest ? incoming.authority : incoming.headers.host) || defaultHostname;
  if (!host) throw new RequestError("Missing host header");
  let scheme;
  if (incoming instanceof Http2ServerRequest) {
    scheme = incoming.scheme;
    if (!(scheme === "http" || scheme === "https")) throw new RequestError("Unsupported scheme");
  } else scheme = incoming.socket && incoming.socket.encrypted ? "https" : "http";
  try {
    req[urlKey] = buildUrl(scheme, host, incomingUrl);
  } catch (e) {
    if (e instanceof RequestError) throw e;
    else throw new RequestError("Invalid URL", { cause: e });
  }
  return req;
};
var defaultContentType = "text/plain; charset=UTF-8";
var responseCache = /* @__PURE__ */ Symbol("responseCache");
var getResponseCache = /* @__PURE__ */ Symbol("getResponseCache");
var cacheKey = /* @__PURE__ */ Symbol("cache");
var GlobalResponse = global.Response;
var Response$1 = class Response$12 {
  #body;
  #init;
  [getResponseCache]() {
    const cache2 = this[cacheKey];
    const liveHeaders = cache2 && cache2[2] instanceof Headers ? cache2[2] : void 0;
    delete this[cacheKey];
    return this[responseCache] ||= new GlobalResponse(this.#body, liveHeaders ? {
      status: this.#init?.status,
      statusText: this.#init?.statusText,
      headers: liveHeaders
    } : this.#init);
  }
  constructor(body, init) {
    let headers;
    this.#body = body;
    if (init instanceof GlobalResponse) {
      const cachedGlobalResponse = init[responseCache];
      if (cachedGlobalResponse) {
        this.#init = cachedGlobalResponse;
        this[getResponseCache]();
        return;
      }
      this.#init = init instanceof Response$12 ? init.#init : init;
      headers = new Headers(init.headers);
    } else this.#init = init;
    if (body == null || typeof body === "string" || typeof body?.getReader !== "undefined" || body instanceof Blob || body instanceof Uint8Array) this[cacheKey] = [
      init?.status || 200,
      body ?? null,
      headers || init?.headers
    ];
  }
  get headers() {
    const cache2 = this[cacheKey];
    if (cache2) {
      if (!(cache2[2] instanceof Headers)) cache2[2] = new Headers(cache2[2] || (cache2[1] === null ? void 0 : { "content-type": defaultContentType }));
      return cache2[2];
    }
    return this[getResponseCache]().headers;
  }
  get status() {
    return this[cacheKey]?.[0] ?? this[getResponseCache]().status;
  }
  get ok() {
    const status = this.status;
    return status >= 200 && status < 300;
  }
};
[
  "body",
  "bodyUsed",
  "redirected",
  "statusText",
  "trailers",
  "type",
  "url"
].forEach((k) => {
  Object.defineProperty(Response$1.prototype, k, { get() {
    return this[getResponseCache]()[k];
  } });
});
[
  "arrayBuffer",
  "blob",
  "clone",
  "formData",
  "json",
  "text"
].forEach((k) => {
  Object.defineProperty(Response$1.prototype, k, { value: function() {
    return this[getResponseCache]()[k]();
  } });
});
Object.defineProperty(Response$1.prototype, /* @__PURE__ */ Symbol.for("nodejs.util.inspect.custom"), { value: function(depth, options, inspectFn) {
  return `Response (lightweight) ${inspectFn({
    status: this.status,
    headers: this.headers,
    ok: this.ok,
    nativeResponse: this[responseCache]
  }, {
    ...options,
    depth: depth == null ? null : depth - 1
  })}`;
} });
Object.setPrototypeOf(Response$1, GlobalResponse);
Object.setPrototypeOf(Response$1.prototype, GlobalResponse.prototype);
var validRedirectUrl = /^https?:\/\/[!#-;=?-[\]_a-z~A-Z]+$/;
var parseRedirectUrl = (url) => {
  if (url instanceof URL) return url.href;
  if (validRedirectUrl.test(url)) return url;
  return new URL(url).href;
};
var validRedirectStatuses = /* @__PURE__ */ new Set([
  301,
  302,
  303,
  307,
  308
]);
Object.defineProperty(Response$1, "redirect", {
  value: function redirect(url, status = 302) {
    if (!validRedirectStatuses.has(status)) throw new RangeError("Invalid status code");
    return new Response$1(null, {
      status,
      headers: { location: parseRedirectUrl(url) }
    });
  },
  writable: true,
  configurable: true
});
Object.defineProperty(Response$1, "json", {
  value: function json(data, init) {
    const body = JSON.stringify(data);
    if (body === void 0) throw new TypeError("The data is not JSON serializable");
    const initHeaders = init?.headers;
    let headers;
    if (initHeaders) {
      headers = new Headers(initHeaders);
      if (!headers.has("content-type")) headers.set("content-type", "application/json");
    } else headers = { "content-type": "application/json" };
    return new Response$1(body, {
      status: init?.status ?? 200,
      statusText: init?.statusText,
      headers
    });
  },
  writable: true,
  configurable: true
});
async function readWithoutBlocking(readPromise) {
  return Promise.race([readPromise, Promise.resolve().then(() => Promise.resolve(void 0))]);
}
function writeFromReadableStreamDefaultReader(reader, writable, currentReadPromise) {
  const cancel = (error) => {
    reader.cancel(error).catch(() => {
    });
  };
  writable.on("close", cancel);
  writable.on("error", cancel);
  (currentReadPromise ?? reader.read()).then(flow, handleStreamError);
  return reader.closed.finally(() => {
    writable.off("close", cancel);
    writable.off("error", cancel);
  });
  function handleStreamError(error) {
    if (error) writable.destroy(error);
  }
  function onDrain() {
    reader.read().then(flow, handleStreamError);
  }
  function flow({ done, value }) {
    try {
      if (done) writable.end();
      else if (!writable.write(value)) writable.once("drain", onDrain);
      else return reader.read().then(flow, handleStreamError);
    } catch (e) {
      handleStreamError(e);
    }
  }
}
function writeFromReadableStream(stream, writable) {
  if (stream.locked) throw new TypeError("ReadableStream is locked.");
  else if (writable.destroyed) return;
  return writeFromReadableStreamDefaultReader(stream.getReader(), writable);
}
var buildOutgoingHttpHeaders = (headers, defaultContentType2) => {
  const res = {};
  if (!(headers instanceof Headers)) headers = new Headers(headers ?? void 0);
  if (headers.has("set-cookie")) {
    const cookies = [];
    for (const [k, v] of headers) if (k === "set-cookie") cookies.push(v);
    else res[k] = v;
    if (cookies.length > 0) res["set-cookie"] = cookies;
  } else for (const [k, v] of headers) res[k] = v;
  if (defaultContentType2) res["content-type"] ??= defaultContentType2;
  return res;
};
var outgoingEnded = /* @__PURE__ */ Symbol("outgoingEnded");
var incomingDraining = /* @__PURE__ */ Symbol("incomingDraining");
var DRAIN_TIMEOUT_MS = 500;
var MAX_DRAIN_BYTES = 64 * 1024 * 1024;
var drainIncoming = (incoming) => {
  const incomingWithDrainState = incoming;
  if (incoming.destroyed || incomingWithDrainState[incomingDraining]) return;
  incomingWithDrainState[incomingDraining] = true;
  if (incoming instanceof Http2ServerRequest) {
    try {
      incoming.stream?.close?.(constants.NGHTTP2_NO_ERROR);
    } catch {
    }
    return;
  }
  let bytesRead = 0;
  const cleanup = () => {
    clearTimeout(timer);
    incoming.off("data", onData);
    incoming.off("end", cleanup);
    incoming.off("error", cleanup);
  };
  const forceClose = () => {
    cleanup();
    const socket = incoming.socket;
    if (socket && !socket.destroyed) {
      if (typeof socket.destroySoon === "function") socket.destroySoon();
      else if (typeof socket.destroy === "function") socket.destroy();
    }
  };
  const timer = setTimeout(forceClose, DRAIN_TIMEOUT_MS);
  timer.unref?.();
  const onData = (chunk) => {
    bytesRead += chunk.length;
    if (bytesRead > MAX_DRAIN_BYTES) forceClose();
  };
  incoming.on("data", onData);
  incoming.on("end", cleanup);
  incoming.on("error", cleanup);
  incoming.resume();
};
var makeCloseHandler = (req, incoming, outgoing, needsBodyCleanup) => () => {
  if (incoming.errored) {
    recordBodyBufferedBeforeDisconnect(incoming);
    req[abortRequest](incoming.errored.toString());
  } else if (!outgoing.writableFinished || incoming instanceof Http2ServerRequest && incoming.aborted) {
    recordBodyBufferedBeforeDisconnect(incoming);
    req[abortRequest]("Client connection prematurely closed.");
  }
  if (needsBodyCleanup && !incoming.readableEnded) setTimeout(() => {
    if (!incoming.readableEnded) setTimeout(() => {
      drainIncoming(incoming);
    });
  });
};
var isImmediateCacheableResponse = (res) => {
  if (!(cacheKey in res)) return false;
  const body = res[cacheKey][1];
  return body === null || typeof body === "string" || body instanceof Uint8Array;
};
var handleRequestError = () => new Response(null, { status: 400 });
var handleFetchError = (e) => new Response(null, { status: e instanceof Error && (e.name === "TimeoutError" || e.constructor.name === "TimeoutError") ? 504 : 500 });
var handleResponseError = (e, outgoing) => {
  const err = e instanceof Error ? e : new Error("unknown error", { cause: e });
  if (err.code === "ERR_STREAM_PREMATURE_CLOSE") console.info("The user aborted a request.");
  else {
    console.error(e);
    if (!outgoing.headersSent) {
      if (outgoing instanceof ServerResponse) outgoing._contentLength = null;
      outgoing.writeHead(500, { "Content-Type": "text/plain" });
    }
    outgoing.end(`Error: ${err.message}`);
    outgoing.destroy(err);
  }
};
var flushHeaders = (outgoing) => {
  if ("flushHeaders" in outgoing && outgoing.writable) outgoing.flushHeaders();
};
var trySetContentLength = (outgoing, status, length) => {
  const http1 = outgoing;
  if (http1._contentLength === null && http1._hasBody && http1.useChunkedEncodingByDefault && !http1._removedContLen && status >= 200 && status !== 204 && status !== 304 && !outgoing.hasHeader("content-length") && !outgoing.hasHeader("transfer-encoding") && !outgoing.hasHeader("trailer")) {
    http1._contentLength = length;
    return true;
  }
  return false;
};
var writeDefaultHeaders = (outgoing, status, length) => {
  if (trySetContentLength(outgoing, status, length)) outgoing.writeHead(status, { "Content-Type": defaultContentType });
  else outgoing.writeHead(status, {
    "Content-Type": defaultContentType,
    "Content-Length": length
  });
};
var responseViaCache = async (res, outgoing) => {
  let [status, body, header] = res[cacheKey];
  if (!header) {
    if (body === null) {
      outgoing.writeHead(status);
      outgoing.end();
    } else if (typeof body === "string") {
      writeDefaultHeaders(outgoing, status, Buffer.byteLength(body));
      outgoing.end(body);
    } else if (body instanceof Uint8Array) {
      writeDefaultHeaders(outgoing, status, body.byteLength);
      outgoing.end(body);
    } else if (body instanceof Blob) {
      writeDefaultHeaders(outgoing, status, body.size);
      outgoing.end(new Uint8Array(await body.arrayBuffer()));
    } else {
      outgoing.writeHead(status, { "Content-Type": defaultContentType });
      flushHeaders(outgoing);
      await writeFromReadableStream(body, outgoing)?.catch((e) => handleResponseError(e, outgoing));
    }
    outgoing[outgoingEnded]?.();
    return;
  }
  let hasContentLength = false;
  let plainHeaders = false;
  let canAutoLength = true;
  if (header instanceof Headers) {
    hasContentLength = header.has("content-length");
    header = buildOutgoingHttpHeaders(header, body === null ? void 0 : defaultContentType);
  } else if (Array.isArray(header)) {
    const headerObj = new Headers(header);
    hasContentLength = headerObj.has("content-length");
    header = buildOutgoingHttpHeaders(headerObj, body === null ? void 0 : defaultContentType);
  } else {
    plainHeaders = true;
    for (const key in header) {
      if (key.length === 14 && key.toLowerCase() === "content-length") {
        hasContentLength = true;
        break;
      }
      if (key.length === 17 && key.toLowerCase() === "transfer-encoding" || key.length === 7 && key.toLowerCase() === "trailer") canAutoLength = false;
    }
  }
  if (!hasContentLength) {
    let length;
    if (typeof body === "string") length = Buffer.byteLength(body);
    else if (body instanceof Uint8Array) length = body.byteLength;
    else if (body instanceof Blob) length = body.size;
    if (length !== void 0 && (!plainHeaders || !canAutoLength || !trySetContentLength(outgoing, status, length))) {
      if (plainHeaders) header = { ...header };
      header["Content-Length"] = length;
    }
  }
  outgoing.writeHead(status, header);
  if (body == null) outgoing.end();
  else if (typeof body === "string" || body instanceof Uint8Array) outgoing.end(body);
  else if (body instanceof Blob) outgoing.end(new Uint8Array(await body.arrayBuffer()));
  else {
    flushHeaders(outgoing);
    await writeFromReadableStream(body, outgoing)?.catch((e) => handleResponseError(e, outgoing));
  }
  outgoing[outgoingEnded]?.();
};
var isPromise = (res) => typeof res.then === "function";
var responseViaResponseObject = async (res, outgoing, options = {}) => {
  if (isPromise(res)) if (options.errorHandler) try {
    res = await res;
  } catch (err) {
    const errRes = await options.errorHandler(err);
    if (!errRes) return;
    res = errRes;
  }
  else res = await res.catch(handleFetchError);
  if (cacheKey in res) return responseViaCache(res, outgoing);
  const resHeaderRecord = buildOutgoingHttpHeaders(res.headers, res.body === null ? void 0 : defaultContentType);
  if (res.body) {
    const reader = res.body.getReader();
    const values = [];
    let done = false;
    let currentReadPromise = void 0;
    if (resHeaderRecord["transfer-encoding"] !== "chunked") {
      let maxReadCount = 2;
      for (let i = 0; i < maxReadCount; i++) {
        currentReadPromise ||= reader.read();
        const chunk = await readWithoutBlocking(currentReadPromise).catch((e) => {
          console.error(e);
          done = true;
        });
        if (!chunk) {
          if (i === 1) {
            await new Promise((resolve2) => setTimeout(resolve2));
            maxReadCount = 3;
            continue;
          }
          break;
        }
        currentReadPromise = void 0;
        if (chunk.value) values.push(chunk.value);
        if (chunk.done) {
          done = true;
          break;
        }
      }
      if (done && !("content-length" in resHeaderRecord)) resHeaderRecord["content-length"] = values.reduce((acc, value) => acc + value.length, 0);
    }
    outgoing.writeHead(res.status, resHeaderRecord);
    values.forEach((value) => {
      outgoing.write(value);
    });
    if (done) outgoing.end();
    else {
      if (values.length === 0) flushHeaders(outgoing);
      await writeFromReadableStreamDefaultReader(reader, outgoing, currentReadPromise);
    }
  } else if (resHeaderRecord[X_ALREADY_SENT]) {
  } else {
    outgoing.writeHead(res.status, resHeaderRecord);
    outgoing.end();
  }
  outgoing[outgoingEnded]?.();
};
var getRequestListener = (fetchCallback, options = {}) => {
  const autoCleanupIncoming = options.autoCleanupIncoming ?? true;
  if (options.overrideGlobalObjects !== false && global.Request !== Request$1) {
    Object.defineProperty(global, "Request", { value: Request$1 });
    Object.defineProperty(global, "Response", { value: Response$1 });
  }
  return async (incoming, outgoing) => {
    let res, req;
    let needsBodyCleanup = false;
    let closeHandlerAttached = false;
    const ensureCloseHandler = () => {
      if (!req || closeHandlerAttached) return;
      closeHandlerAttached = true;
      outgoing.on("close", makeCloseHandler(req, incoming, outgoing, needsBodyCleanup));
    };
    try {
      req = newRequest(incoming, options.hostname);
      needsBodyCleanup = autoCleanupIncoming && !(incoming.method === "GET" || incoming.method === "HEAD");
      if (needsBodyCleanup) {
        incoming[wrapBodyStream] = true;
        if (incoming instanceof Http2ServerRequest) outgoing[outgoingEnded] = () => {
          if (!incoming.readableEnded) setTimeout(() => {
            if (!incoming.readableEnded) setTimeout(() => {
              incoming.destroy();
              outgoing.destroy();
            });
          });
        };
      }
      res = fetchCallback(req, {
        incoming,
        outgoing
      });
      if (!isPromise(res) && isImmediateCacheableResponse(res)) {
        if (needsBodyCleanup && !incoming.readableEnded) outgoing.once("finish", () => {
          if (!incoming.readableEnded) drainIncoming(incoming);
        });
        return responseViaCache(res, outgoing);
      }
      ensureCloseHandler();
    } catch (e) {
      if (!res) if (options.errorHandler) {
        ensureCloseHandler();
        res = await options.errorHandler(req ? e : toRequestError(e));
        if (!res) return;
      } else if (!req) res = handleRequestError();
      else res = handleFetchError(e);
      else return handleResponseError(e, outgoing);
    }
    try {
      return await responseViaResponseObject(res, outgoing, options);
    } catch (e) {
      return handleResponseError(e, outgoing);
    }
  };
};
var CloseEvent = globalThis.CloseEvent ?? class extends Event {
  #eventInitDict;
  constructor(type, eventInitDict = {}) {
    super(type, eventInitDict);
    this.#eventInitDict = eventInitDict;
  }
  get wasClean() {
    return this.#eventInitDict.wasClean ?? false;
  }
  get code() {
    return this.#eventInitDict.code ?? 0;
  }
  get reason() {
    return this.#eventInitDict.reason ?? "";
  }
};
var ErrorEvent = globalThis.ErrorEvent ?? class extends Event {
  #eventInitDict;
  constructor(type, eventInitDict = {}) {
    super(type, eventInitDict);
    this.#eventInitDict = eventInitDict;
  }
  get message() {
    return this.#eventInitDict.message ?? "";
  }
  get filename() {
    return this.#eventInitDict.filename ?? "";
  }
  get lineno() {
    return this.#eventInitDict.lineno ?? 0;
  }
  get colno() {
    return this.#eventInitDict.colno ?? 0;
  }
  get error() {
    return this.#eventInitDict.error ?? null;
  }
};
var generateConnectionSymbol = () => /* @__PURE__ */ Symbol("connection");
var CONNECTION_SYMBOL_KEY = /* @__PURE__ */ Symbol("CONNECTION_SYMBOL_KEY");
var WAIT_FOR_WEBSOCKET_SYMBOL = /* @__PURE__ */ Symbol("WAIT_FOR_WEBSOCKET_SYMBOL");
var responseHeadersToSkip = /* @__PURE__ */ new Set([
  "connection",
  "content-length",
  "keep-alive",
  "proxy-authenticate",
  "proxy-authorization",
  "te",
  "trailer",
  "transfer-encoding",
  "upgrade",
  "sec-websocket-accept",
  "sec-websocket-extensions",
  "sec-websocket-protocol"
]);
var appendResponseHeaders = (headers, responseHeaders) => {
  if (!responseHeaders) return;
  responseHeaders.forEach((value, key) => {
    if (responseHeadersToSkip.has(key.toLowerCase())) return;
    headers.push(`${key}: ${value}`);
  });
};
var rejectUpgradeRequest = (socket, status, responseHeaders) => {
  if (socket.destroyed) return;
  const responseLines = ["Connection: close", "Content-Length: 0"];
  appendResponseHeaders(responseLines, responseHeaders);
  socket.end(`HTTP/1.1 ${status.toString()} ${STATUS_CODES[status] ?? ""}\r
${responseLines.join("\r\n")}\r
\r
`);
};
var createUpgradeRequest = (request) => {
  const protocol = request.socket.encrypted ? "https" : "http";
  const incomingUrl = request.url ?? "/";
  let url;
  if (incomingUrl[0] !== "/" && (incomingUrl.startsWith("http://") || incomingUrl.startsWith("https://"))) {
    validateRequestTarget(incomingUrl);
    url = new URL(incomingUrl).href;
  } else url = buildUrl(protocol, request.headers.host ?? "localhost", incomingUrl);
  const headers = new Headers();
  for (const key in request.headers) {
    const value = request.headers[key];
    if (!value) continue;
    headers.append(key, Array.isArray(value) ? value[0] : value);
  }
  return new Request(url, { headers });
};
var setupWebSocket = (options) => {
  const { server, fetchCallback, wss } = options;
  const waiterMap = /* @__PURE__ */ new Map();
  wss.on("connection", (ws, request) => {
    const waiter = waiterMap.get(request);
    if (waiter) {
      waiter.resolve(ws);
      waiterMap.delete(request);
    }
  });
  const rejectWaiter = (request) => {
    const waiter = waiterMap.get(request);
    if (waiter) {
      waiterMap.delete(request);
      waiter.reject(/* @__PURE__ */ new Error("WebSocket handshake aborted"));
    }
  };
  const waitForWebSocket = (request, connectionSymbol) => {
    return new Promise((resolve2, reject) => {
      waiterMap.set(request, {
        resolve: resolve2,
        reject,
        connectionSymbol
      });
    });
  };
  server.on("upgrade", async (request, socket, head) => {
    if (request.headers.upgrade?.toLowerCase() !== "websocket") return;
    const ignoreSocketError = () => {
    };
    const reclaimWaiterOnClose = () => rejectWaiter(request);
    socket.on("error", ignoreSocketError);
    socket.once("close", reclaimWaiterOnClose);
    const env = {
      incoming: request,
      outgoing: void 0,
      wss,
      [WAIT_FOR_WEBSOCKET_SYMBOL]: waitForWebSocket
    };
    let status = 400;
    let responseHeaders;
    try {
      const response = await fetchCallback(createUpgradeRequest(request), env);
      if (response instanceof Response) {
        status = response.status;
        responseHeaders = response.headers;
      }
    } catch (error) {
      if (server.listenerCount("upgrade") === 1) rejectUpgradeRequest(socket, error instanceof RequestError ? 400 : 500);
      return;
    }
    if (socket.destroyed) {
      rejectWaiter(request);
      return;
    }
    const waiter = waiterMap.get(request);
    if (!waiter || waiter.connectionSymbol !== env[CONNECTION_SYMBOL_KEY]) {
      rejectWaiter(request);
      if (server.listenerCount("upgrade") === 1) rejectUpgradeRequest(socket, status, responseHeaders);
      return;
    }
    const addResponseHeaders = (headers) => {
      appendResponseHeaders(headers, responseHeaders);
    };
    wss.on("headers", addResponseHeaders);
    try {
      wss.handleUpgrade(request, socket, head, (ws) => {
        socket.off("close", reclaimWaiterOnClose);
        socket.off("error", ignoreSocketError);
        wss.emit("connection", ws, request);
      });
    } finally {
      wss.off("headers", addResponseHeaders);
    }
  });
  server.on("close", () => {
    wss.close();
  });
};
var upgradeWebSocket = defineWebSocketHelper(async (c, events, options) => {
  if (c.req.header("upgrade")?.toLowerCase() !== "websocket") return;
  const env = c.env;
  const waitForWebSocket = env[WAIT_FOR_WEBSOCKET_SYMBOL];
  if (!waitForWebSocket || !env.incoming) return new Response(null, { status: 500 });
  const connectionSymbol = generateConnectionSymbol();
  env[CONNECTION_SYMBOL_KEY] = connectionSymbol;
  (async () => {
    let ws;
    try {
      ws = await waitForWebSocket(env.incoming, connectionSymbol);
    } catch {
      return;
    }
    const messagesReceivedInStarting = [];
    const bufferMessage = (data, isBinary) => {
      messagesReceivedInStarting.push([data, isBinary]);
    };
    ws.on("message", bufferMessage);
    const ctx = {
      binaryType: "arraybuffer",
      close(code, reason) {
        ws.close(code, reason);
      },
      protocol: ws.protocol,
      raw: ws,
      get readyState() {
        return ws.readyState;
      },
      send(source, opts) {
        ws.send(source, { compress: opts?.compress });
      },
      url: new URL(c.req.url)
    };
    try {
      events?.onOpen?.(new Event("open"), ctx);
    } catch (e) {
      (options?.onError ?? console.error)(e);
    }
    const handleMessage = (data, isBinary) => {
      const datas = Array.isArray(data) ? data : [data];
      for (const data2 of datas) try {
        events?.onMessage?.(new MessageEvent("message", { data: isBinary ? data2 instanceof ArrayBuffer ? data2 : data2.buffer.slice(data2.byteOffset, data2.byteOffset + data2.byteLength) : typeof data2 === "string" ? data2 : Buffer.from(data2).toString("utf-8") }), ctx);
      } catch (e) {
        (options?.onError ?? console.error)(e);
      }
    };
    ws.off("message", bufferMessage);
    for (const message of messagesReceivedInStarting) handleMessage(...message);
    ws.on("message", (data, isBinary) => {
      handleMessage(data, isBinary);
    });
    ws.on("close", (code, reason) => {
      try {
        events?.onClose?.(new CloseEvent("close", {
          code,
          reason: reason.toString()
        }), ctx);
      } catch (e) {
        (options?.onError ?? console.error)(e);
      }
    });
    ws.on("error", (error) => {
      try {
        events?.onError?.(new ErrorEvent("error", { error }), ctx);
      } catch (e) {
        (options?.onError ?? console.error)(e);
      }
    });
  })();
  return new Response();
});
var createAdaptorServer = (options) => {
  const fetchCallback = options.fetch;
  const requestListener = getRequestListener(fetchCallback, {
    hostname: options.hostname,
    overrideGlobalObjects: options.overrideGlobalObjects,
    autoCleanupIncoming: options.autoCleanupIncoming
  });
  const server = (options.createServer || createServer)(options.serverOptions || {}, requestListener);
  if (options.websocket && options.websocket.server) {
    if (options.websocket.server.options.noServer !== true) throw new Error("WebSocket server must be created with { noServer: true } option");
    setupWebSocket({
      server,
      fetchCallback,
      wss: options.websocket.server
    });
  }
  return server;
};
var serve = (options, listeningListener) => {
  const server = createAdaptorServer(options);
  server.listen(options?.port ?? 3e3, options.hostname, () => {
    const serverInfo = server.address();
    listeningListener && listeningListener(serverInfo);
  });
  return server;
};

// ../../usr/local/lib/node_modules/@iskra/apps/dist/apps-client.js
var import__2 = __toESM(require__());
import { randomUUID } from "node:crypto";

// ../../usr/local/lib/node_modules/@iskra/apps/dist/app-api-profile.generated.js
var appApiProfile = Object.freeze({
  "protocol": "app-api-v1",
  "api_version": "1",
  "openapi_version": "3.1.1",
  "issuer": "iskra-app-api",
  "token_type": "iskra-app-api+jwt",
  "service_path": "/__iskra_apps_api",
  "method_prefix": "/__iskra_app_api/methods/",
  "document_path": "/__iskra_app_api/openapi.json",
  "operation_pattern": "^[a-z][a-z0-9_]*(\\.[a-z][a-z0-9_]*)*$",
  "max_document_bytes": 262144,
  "max_probe_report_bytes": 1048576,
  "max_args_bytes": 65536,
  "max_envelope_bytes": 98304,
  "max_result_bytes": 1048576,
  "max_page_size": 100,
  "max_methods": 100,
  "max_operation_length": 96,
  "max_schema_nodes": 1e3,
  "max_schema_depth": 16,
  "max_summary_length": 160,
  "max_description_length": 2e3,
  "call_timeout_ms": 1e4,
  "token_ttl_ms": 15e3,
  "clock_skew_ms": 2e3,
  "max_concurrency": 64,
  "max_source_concurrency": 8,
  "max_token_bytes": 16384,
  "max_action_key_bytes": 128,
  "max_error_path_length": 256,
  "schema_node_schema": {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "additionalProperties": false,
    "$defs": {
      "typeName": {
        "type": "string",
        "enum": [
          "object",
          "array",
          "string",
          "number",
          "integer",
          "boolean",
          "null"
        ]
      },
      "count": {
        "type": "integer",
        "minimum": 0,
        "maximum": 2147483647
      },
      "subschema": {
        "type": [
          "object",
          "boolean"
        ]
      }
    },
    "properties": {
      "type": {
        "anyOf": [
          {
            "$ref": "#/$defs/typeName"
          },
          {
            "type": "array",
            "minItems": 2,
            "maxItems": 2,
            "uniqueItems": true,
            "items": {
              "$ref": "#/$defs/typeName"
            }
          }
        ]
      },
      "properties": {
        "type": "object",
        "propertyNames": {
          "not": {
            "const": "__proto__"
          }
        }
      },
      "required": {
        "type": "array",
        "items": {
          "type": "string"
        },
        "uniqueItems": true
      },
      "additionalProperties": {
        "$ref": "#/$defs/subschema"
      },
      "$ref": {
        "type": "string"
      },
      "items": {
        "$ref": "#/$defs/subschema"
      },
      "enum": {
        "type": "array",
        "minItems": 1,
        "uniqueItems": true
      },
      "const": {},
      "minimum": {
        "type": "number"
      },
      "maximum": {
        "type": "number"
      },
      "exclusiveMinimum": {
        "type": "number"
      },
      "exclusiveMaximum": {
        "type": "number"
      },
      "minLength": {
        "$ref": "#/$defs/count"
      },
      "maxLength": {
        "$ref": "#/$defs/count"
      },
      "minItems": {
        "$ref": "#/$defs/count"
      },
      "maxItems": {
        "$ref": "#/$defs/count"
      },
      "title": {
        "type": "string"
      },
      "description": {
        "type": "string"
      },
      "examples": {
        "type": "array"
      }
    }
  }
});

// ../../usr/local/lib/node_modules/@iskra/apps/dist/app-api-schema.js
var import__ = __toESM(require__());
var ajv = new import__.Ajv2020({ strict: true, strictTypes: false, strictRequired: false, allowUnionTypes: true, ownProperties: true, allErrors: false, coerceTypes: false, useDefaults: false, removeAdditional: false });
var validateNode = ajv.compile(appApiProfile.schema_node_schema);

// ../../usr/local/lib/node_modules/@iskra/apps/dist/apps-client.js
var uuidPattern = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/;
var operationPattern = new RegExp(appApiProfile.operation_pattern);
var uuidSchema = { type: "string", pattern: uuidPattern.source };
var versionSchema = { type: "string", const: "1" };
var hashSchema = { type: "string", pattern: "^[a-f0-9]{64}$" };
var operationSchema = { type: "string", pattern: appApiProfile.operation_pattern, maxLength: appApiProfile.max_operation_length };
var effectSchema = { type: "string", enum: ["read", "write"] };
var businessSchema = { type: ["object", "boolean"] };
var methodSchema = { type: "object", additionalProperties: false, required: ["operation_id", "summary", "description", "effect", "arguments_schema", "result_schema"], properties: { operation_id: operationSchema, summary: { type: "string", maxLength: appApiProfile.max_summary_length }, description: { type: "string", maxLength: appApiProfile.max_description_length }, effect: effectSchema, arguments_schema: businessSchema, result_schema: businessSchema, schemas: { type: "object", additionalProperties: businessSchema }, errors: { type: "object", propertyNames: { pattern: "^[45][0-9]{2}$" }, additionalProperties: { type: "string", minLength: 1, maxLength: appApiProfile.max_description_length } } } };
var catalogSchema = { type: "object", additionalProperties: false, required: ["apps", "methods"], properties: {
  apps: { type: "array", maxItems: appApiProfile.max_page_size, items: { type: "object", additionalProperties: false, required: ["app_id", "title", "openapi_url", "runtime_available"], properties: { app_id: uuidSchema, title: { type: "string" }, openapi_url: { type: "string", minLength: 1 }, runtime_available: { type: "boolean" }, api_version: versionSchema, app_version: { type: "string", minLength: 1 } } } },
  methods: { type: "array", maxItems: appApiProfile.max_methods, items: methodSchema },
  app_id: uuidSchema,
  api_version: versionSchema,
  app_version: { type: "string", minLength: 1 },
  contract_hash: hashSchema,
  next_cursor: { type: "string", minLength: 1, maxLength: 2048 },
  connection: { type: "object", additionalProperties: false, required: ["source_app_id", "target_app_id", "api_version", "contract_hash", "methods"], properties: { source_app_id: uuidSchema, target_app_id: uuidSchema, api_version: versionSchema, contract_hash: hashSchema, methods: { type: "array", minItems: 1, maxItems: appApiProfile.max_methods, items: { type: "object", additionalProperties: false, required: ["operation_id", "effect"], properties: { operation_id: operationSchema, effect: effectSchema } } } } }
} };
var validateCatalog = new import__2.Ajv2020({ strict: true, strictTypes: false, ownProperties: true, coerceTypes: false, useDefaults: false, removeAdditional: false }).compile(catalogSchema);

// ../../usr/local/lib/node_modules/@iskra/apps/dist/manifest.js
var import__3 = __toESM(require__());
var import_ajv_formats = __toESM(require_dist());

// ../../usr/local/lib/node_modules/@iskra/apps/dist/schema.generated.js
var manifestSchema = {
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "title": "\u0418\u0441\u043A\u0440\u0430 \u2014 \u043C\u0430\u043D\u0438\u0444\u0435\u0441\u0442 \u043F\u0440\u0438\u043B\u043E\u0436\u0435\u043D\u0438\u044F (app.json)",
  "description": "\u0415\u0434\u0438\u043D\u0438\u0446\u0430 \u043F\u0443\u0431\u043B\u0438\u043A\u0430\u0446\u0438\u0438 \u0431\u0430\u043D\u0434\u043B\u0430 \u043F\u0440\u0438\u043B\u043E\u0436\u0435\u043D\u0438\u044F (Apps \u0444\u0430\u0437\u0430 1, \u044D\u0442\u0430\u043F A). \u0421\u043C. docs/superpowers/specs/2026-07-26-iskra-apps-design.md \u2014 \xAB\u0415\u0434\u0438\u043D\u0438\u0446\u0430 \u043F\u0443\u0431\u043B\u0438\u043A\u0430\u0446\u0438\u0438\xBB.",
  "type": "object",
  "additionalProperties": false,
  "required": [
    "name",
    "version",
    "entry",
    "health",
    "access",
    "storage"
  ],
  "properties": {
    "name": {
      "description": 'Slug \u043F\u0440\u0438\u043B\u043E\u0436\u0435\u043D\u0438\u044F (RFC 1123 label). \u0414\u043E\u043C\u0435\u043D\u043D\u044B\u0435 \u043E\u0442\u043A\u0430\u0437\u044B (xn-- \u043F\u0440\u0435\u0444\u0438\u043A\u0441, "--" \u0432 \u043F\u043E\u0437\u0438\u0446\u0438\u044F\u0445 3\u20134, \u0440\u0435\u0437\u0435\u0440\u0432\u043D\u044B\u0439 \u0441\u043F\u0438\u0441\u043E\u043A) \u043F\u0440\u043E\u0432\u0435\u0440\u044F\u0435\u0442 manifest.go \u2014 \u0441\u0445\u0435\u043C\u0430 \u0432\u044B\u0440\u0430\u0436\u0430\u0435\u0442 \u0442\u043E\u043B\u044C\u043A\u043E \u0433\u0440\u0430\u043C\u043C\u0430\u0442\u0438\u043A\u0443.',
      "type": "string",
      "pattern": "^[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?$",
      "maxLength": 63
    },
    "version": {
      "description": 'Semver \u0431\u0435\u0437 build-\u043C\u0435\u0442\u0430\u0434\u0430\u043D\u043D\u044B\u0445, \u0441\u0442\u0440\u043E\u0447\u043D\u044B\u0435 \u0431\u0443\u043A\u0432\u044B \u0432 prerelease. \u041F\u043E\u0434\u0441\u0442\u0440\u043E\u043A\u0430 ".." \u043E\u0442\u0434\u0435\u043B\u044C\u043D\u043E \u0437\u0430\u043F\u0440\u0435\u0449\u0435\u043D\u0430 manifest.go.',
      "type": "string",
      "pattern": "^\\d+\\.\\d+\\.\\d+(-[0-9a-z][0-9a-z.-]{0,30})?$",
      "maxLength": 48
    },
    "entry": {
      "description": "\u041F\u0443\u0442\u044C \u0432\u0445\u043E\u0434\u0430 \u0441\u0435\u0440\u0432\u0435\u0440\u0430. \u0424\u0438\u043A\u0441\u0438\u0440\u043E\u0432\u0430\u043D \u043F\u043B\u0430\u0442\u0444\u043E\u0440\u043C\u043E\u0439 \u2014 \u0430\u0432\u0442\u043E\u0440\u043E\u043C \u043D\u0435 \u0437\u0430\u0434\u0430\u0451\u0442\u0441\u044F.",
      "type": "string",
      "const": "server.js"
    },
    "health": {
      "description": "\u041F\u0443\u0442\u044C \u043F\u0440\u043E\u0432\u0435\u0440\u043A\u0438 \u0436\u0438\u0432\u043E\u0441\u0442\u0438 \u0444\u0438\u043A\u0441\u0438\u0440\u043E\u0432\u0430\u043D \u043F\u043B\u0430\u0442\u0444\u043E\u0440\u043C\u043E\u0439; \u043C\u0430\u043D\u0438\u0444\u0435\u0441\u0442 \u0442\u043E\u043B\u044C\u043A\u043E \u043F\u043E\u0434\u0442\u0432\u0435\u0440\u0436\u0434\u0430\u0435\u0442 \u043F\u043E\u0434\u0434\u0435\u0440\u0436\u043A\u0443.",
      "type": "boolean",
      "const": true
    },
    "access": {
      "description": "\u0420\u0435\u0436\u0438\u043C \u0434\u043E\u0441\u0442\u0443\u043F\u0430. \u0412\u044B\u0431\u0435\u0440\u0438\u0442\u0435 public \u0434\u043B\u044F \u0432\u043D\u0435\u0448\u043D\u0435\u0439 \u043F\u0443\u0431\u043B\u0438\u043A\u0430\u0446\u0438\u0438 \u043F\u043E \u0442\u0435\u043A\u0443\u0449\u0435\u043C\u0443 \u043F\u0440\u0430\u0432\u0443 \u0432\u043B\u0430\u0434\u0435\u043B\u044C\u0446\u0430; private \u0434\u043E\u0441\u0442\u0443\u043F\u0435\u043D \u0432\u043B\u0430\u0434\u0435\u043B\u044C\u0446\u0443, org \u2014 \u0441\u043E\u0442\u0440\u0443\u0434\u043D\u0438\u043A\u0430\u043C \u043E\u0440\u0433\u0430\u043D\u0438\u0437\u0430\u0446\u0438\u0438.",
      "type": "string",
      "enum": [
        "private",
        "org",
        "public"
      ]
    },
    "storage": {
      "type": "object",
      "additionalProperties": false,
      "required": [
        "kind"
      ],
      "properties": {
        "kind": {
          "type": "string",
          "enum": [
            "sqlite"
          ]
        }
      }
    },
    "api": {
      "description": "\u041F\u043E\u0434\u043A\u043B\u044E\u0447\u0435\u043D\u0438\u0435 AppBridge: SDK \u043F\u0443\u0431\u043B\u0438\u043A\u0443\u0435\u0442 \u043E\u043F\u0438\u0441\u0430\u043D\u0438\u0435 \u0438 \u0437\u0430\u0449\u0438\u0449\u0451\u043D\u043D\u044B\u0435 \u043E\u0431\u0440\u0430\u0431\u043E\u0442\u0447\u0438\u043A\u0438 \u0432\u043D\u0443\u0442\u0440\u0435\u043D\u043D\u0435\u0433\u043E API.",
      "type": "object",
      "additionalProperties": false,
      "required": [
        "kind"
      ],
      "properties": {
        "kind": {
          "type": "string",
          "const": "openapi-3.1"
        }
      }
    },
    "secrets": {
      "description": "\u0414\u0435\u043A\u043B\u0430\u0440\u0430\u0446\u0438\u044F \u0441\u0435\u043A\u0440\u0435\u0442\u043D\u044B\u0445 \u0441\u043B\u043E\u0442\u043E\u0432 \u043F\u0440\u0438\u043B\u043E\u0436\u0435\u043D\u0438\u044F.",
      "type": "array",
      "items": {
        "type": "object",
        "additionalProperties": false,
        "required": [
          "slot",
          "scope"
        ],
        "properties": {
          "slot": {
            "type": "string",
            "pattern": "^[a-z0-9_]{1,64}$"
          },
          "scope": {
            "description": "app \u2014 \u043E\u0431\u0449\u0438\u0439 \u0441\u043B\u043E\u0442, \u0437\u043D\u0430\u0447\u0435\u043D\u0438\u0435 \u0437\u0430\u0434\u0430\u0451\u0442 \u0432\u043B\u0430\u0434\u0435\u043B\u0435\u0446; viewer \u2014 \u043B\u0438\u0447\u043D\u044B\u0439 \u0441\u043B\u043E\u0442 \u043A\u0430\u0436\u0434\u043E\u0433\u043E \u0437\u0440\u0438\u0442\u0435\u043B\u044F.",
            "type": "string",
            "enum": [
              "app",
              "viewer"
            ]
          }
        }
      }
    }
  }
};

// ../../usr/local/lib/node_modules/@iskra/apps/dist/manifest.js
var ajv2 = new import__3.Ajv2020({ allErrors: true, strict: true });
var addFormats = import_ajv_formats.default;
addFormats(ajv2);
var validateSchema = ajv2.compile(manifestSchema);

// ../../usr/local/lib/node_modules/@iskra/apps/dist/primitives.js
import { createHmac, randomBytes, scrypt as scryptCallback, timingSafeEqual } from "node:crypto";
import { posix } from "node:path";
var sessionTTLSeconds = 24 * 60 * 60;
function appBasePath(env = process.env) {
  const raw2 = env.APP_BASE_PATH;
  if (!raw2 || !raw2.startsWith("/") || raw2.includes("?") || raw2.includes("#")) {
    throw new Error("APP_BASE_PATH \u043E\u0431\u044F\u0437\u0430\u043D \u0431\u044B\u0442\u044C \u0430\u0431\u0441\u043E\u043B\u044E\u0442\u043D\u044B\u043C URL path");
  }
  const normalized = posix.normalize(raw2);
  return normalized === "/" ? "/" : normalized.replace(/\/$/, "");
}
function appDataPath(relativePath, env = process.env) {
  const root = env.DATA_DIR;
  if (!root || !posix.isAbsolute(root))
    throw new Error("DATA_DIR \u043E\u0431\u044F\u0437\u0430\u043D \u0431\u044B\u0442\u044C \u0430\u0431\u0441\u043E\u043B\u044E\u0442\u043D\u044B\u043C \u043F\u0443\u0442\u0451\u043C");
  if (!relativePath || posix.isAbsolute(relativePath) || relativePath.split("/").includes("..")) {
    throw new Error("\u043F\u0443\u0442\u044C \u0434\u0430\u043D\u043D\u044B\u0445 \u043E\u0431\u044F\u0437\u0430\u043D \u043E\u0441\u0442\u0430\u0432\u0430\u0442\u044C\u0441\u044F \u0432\u043D\u0443\u0442\u0440\u0438 DATA_DIR");
  }
  return posix.join(root, relativePath);
}

// ../../usr/local/lib/node_modules/@iskra/apps/dist/starter.js
var APP_STYLES = ["iskra", "strict", "showcase"];
function isAppStyle(value) {
  return APP_STYLES.includes(value);
}

// ../../usr/local/lib/node_modules/@iskra/apps/dist/ui.js
import { createHash } from "node:crypto";

// ../../usr/local/lib/node_modules/@iskra/apps/dist/styles.generated.js
var appStylesheet = '/* \u041E\u0431\u0449\u0438\u0439 \u0432\u0438\u0437\u0443\u0430\u043B\u044C\u043D\u044B\u0439 \u0441\u043B\u043E\u0439 \u043F\u0440\u0438\u043B\u043E\u0436\u0435\u043D\u0438\u0439 \u0418\u0441\u043A\u0440\u044B.\n\n   \u041F\u0440\u0438\u043B\u043E\u0436\u0435\u043D\u0438\u0435 \u043F\u043E\u043B\u0443\u0447\u0430\u0435\u0442 \u0435\u0433\u043E \u0446\u0435\u043B\u0438\u043A\u043E\u043C: `appStylesheetResponse` \u043E\u0442\u0434\u0430\u0451\u0442 \u044D\u0442\u043E\u0442 \u0444\u0430\u0439\u043B\n   \u043C\u0430\u0440\u0448\u0440\u0443\u0442\u043E\u043C \u0441\u0430\u043C\u043E\u0433\u043E \u043F\u0440\u0438\u043B\u043E\u0436\u0435\u043D\u0438\u044F, \u0430 `appPage` \u043F\u043E\u0434\u043A\u043B\u044E\u0447\u0430\u0435\u0442 \u0441\u0441\u044B\u043B\u043A\u043E\u0439. \u0410\u0432\u0442\u043E\u0440\u0443 \u043D\u0435 \u043D\u0443\u0436\u043D\u043E\n   \u043D\u0438 \u043F\u0438\u0441\u0430\u0442\u044C \u043E\u0444\u043E\u0440\u043C\u043B\u0435\u043D\u0438\u0435, \u043D\u0438 \u043A\u043B\u0430\u0441\u0442\u044C \u0444\u0430\u0439\u043B \u0432 \u0431\u0430\u043D\u0434\u043B \u2014 \u0441\u043B\u043E\u0439 \u0435\u0434\u0435\u0442 \u0432\u043D\u0443\u0442\u0440\u0438 @iskra/apps\n   \u0438 \u043F\u0440\u0438\u0441\u0442\u0451\u0433\u043D\u0443\u0442 \u043A \u0432\u0435\u0440\u0441\u0438\u0438 \u0431\u0430\u043D\u0434\u043B\u0430, \u043A\u0430\u043A \u0438 \u043E\u0441\u0442\u0430\u043B\u044C\u043D\u044B\u0435 \u0437\u0430\u043A\u0440\u044B\u0442\u044B\u0435 \u0437\u0430\u0432\u0438\u0441\u0438\u043C\u043E\u0441\u0442\u0438.\n\n   \u041F\u0430\u043B\u0438\u0442\u0440\u0430 \u0432\u0437\u044F\u0442\u0430 \u0438\u0437 design-guide \u0418\u0441\u043A\u0440\u044B, \u0447\u0442\u043E\u0431\u044B \u043F\u0440\u0438\u043B\u043E\u0436\u0435\u043D\u0438\u0435 \u043D\u0435 \u0432\u044B\u0433\u043B\u044F\u0434\u0435\u043B\u043E \u0447\u0443\u0436\u0438\u043C\n   \u0440\u044F\u0434\u043E\u043C \u0441 \u043D\u0435\u0439: \u0442\u0451\u043F\u043B\u044B\u0439 \u043D\u0435\u0439\u0442\u0440\u0430\u043B\u044C\u043D\u044B\u0439 \u0444\u043E\u043D, \u0430\u043C\u0431\u0435\u0440 \u0435\u0434\u0438\u043D\u0441\u0442\u0432\u0435\u043D\u043D\u044B\u043C \u0430\u043A\u0446\u0435\u043D\u0442\u043E\u043C, \u0433\u0440\u0430\u043D\u0438\u0446\u044B\n   \u043D\u0438\u0437\u043A\u043E\u0439 \u043A\u043E\u043D\u0442\u0440\u0430\u0441\u0442\u043D\u043E\u0441\u0442\u0438. \u0417\u043D\u0430\u0447\u0435\u043D\u0438\u044F \u043F\u0440\u043E\u0434\u0443\u0431\u043B\u0438\u0440\u043E\u0432\u0430\u043D\u044B \u0437\u0434\u0435\u0441\u044C \u043D\u0430\u043C\u0435\u0440\u0435\u043D\u043D\u043E \u2014 \u0431\u0430\u043D\u0434\u043B\n   \u043F\u0440\u0438\u043B\u043E\u0436\u0435\u043D\u0438\u044F \u0437\u0430\u043A\u0440\u044B\u0442\u044B\u0439, \u0442\u044F\u043D\u0443\u0442\u044C \u0441\u0442\u0438\u043B\u0438 \u0418\u0441\u043A\u0440\u044B \u0435\u043C\u0443 \u043D\u0435\u043E\u0442\u043A\u0443\u0434\u0430.\n\n   \u0412\u043D\u0435\u0448\u043D\u0438\u0445 \u0440\u0435\u0441\u0443\u0440\u0441\u043E\u0432 \u043D\u0435\u0442 \u043D\u0438 \u043E\u0434\u043D\u043E\u0433\u043E: \u0440\u0435\u043A\u043E\u043C\u0435\u043D\u0434\u0443\u0435\u043C\u0430\u044F \u043F\u043E\u043B\u0438\u0442\u0438\u043A\u0430 \u0441\u043E\u0434\u0435\u0440\u0436\u0438\u043C\u043E\u0433\u043E\n   (default-src \'self\') \u0437\u0430\u0433\u0440\u0443\u0437\u043A\u0443 \u0441\u043E \u0441\u0442\u043E\u0440\u043E\u043D\u044B \u0437\u0430\u043F\u0440\u0435\u0449\u0430\u0435\u0442, \u043F\u043E\u044D\u0442\u043E\u043C\u0443 \u0448\u0440\u0438\u0444\u0442 \u2014\n   \u0441\u0438\u0441\u0442\u0435\u043C\u043D\u044B\u0439 \u0441\u0442\u0435\u043A, \u0437\u043D\u0430\u043A \u0431\u0440\u0435\u043D\u0434\u0430 \u2014 inline SVG \u0432 \u0440\u0430\u0437\u043C\u0435\u0442\u043A\u0435, \u0430 \u043C\u0430\u0440\u043A\u0435\u0440\u044B \u0438 \u043A\u0440\u0443\u0442\u0438\u043B\u043A\u0430\n   \u043D\u0430\u0440\u0438\u0441\u043E\u0432\u0430\u043D\u044B \u0441\u0440\u0435\u0434\u0441\u0442\u0432\u0430\u043C\u0438 CSS.\n\n   \u041E\u0444\u043E\u0440\u043C\u043B\u0435\u043D\u044B \u0438 \u0433\u043E\u043B\u044B\u0435 \u044D\u043B\u0435\u043C\u0435\u043D\u0442\u044B (main, h1, table, button, input), \u0430 \u043D\u0435 \u0442\u043E\u043B\u044C\u043A\u043E\n   \u043A\u043B\u0430\u0441\u0441\u044B: \u044D\u043A\u0440\u0430\u043D, \u0441\u043E\u0431\u0440\u0430\u043D\u043D\u044B\u0439 \u0431\u0435\u0437 \u0435\u0434\u0438\u043D\u043E\u0433\u043E \u043A\u043B\u0430\u0441\u0441\u0430, \u043E\u0431\u044F\u0437\u0430\u043D \u0432\u044B\u0433\u043B\u044F\u0434\u0435\u0442\u044C \u0437\u0430\u043A\u043E\u043D\u0447\u0435\u043D\u043D\u044B\u043C \u2014\n   \u043A\u043B\u0430\u0441\u0441\u044B \u0443\u0442\u043E\u0447\u043D\u044F\u044E\u0442 \u0440\u0430\u0441\u043A\u043B\u0430\u0434\u043A\u0443, \u0430 \u043D\u0435 \u0432\u043A\u043B\u044E\u0447\u0430\u044E\u0442 \u0435\u0451. */\n\n:root {\n  color-scheme: light dark;\n\n  --bg: #fbf9f7;\n  --panel: #f6f3f1;\n  --surface: #ffffff;\n  --surface-sunken: #faf8f6;\n\n  --text: #171717;\n  --text-soft: #6e6e6e;\n  --text-muted: #959595;\n\n  --border: rgb(55 50 47 / 12%);\n  --border-strong: rgb(55 50 47 / 22%);\n  --hover: rgb(131 121 114 / 10%);\n\n  --accent: #aa5c03;\n  --accent-hover: #d97706;\n  --accent-contrast: #ffffff;\n  --accent-soft: rgb(253 205 166 / 35%);\n  --accent-border: rgb(170 92 3 / 35%);\n\n  --success: #047857;\n  --success-soft: rgb(4 120 87 / 10%);\n  --danger: #dc2626;\n  --danger-soft: rgb(220 38 38 / 10%);\n  --danger-border: rgb(220 38 38 / 25%);\n\n  --radius: 10px;\n  --radius-sm: 7px;\n  --shadow: 0 1px 2px rgb(23 23 23 / 4%), 0 4px 16px rgb(23 23 23 / 5%);\n\n  --font: 14px/1.55 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;\n  --page-width: 1180px;\n\n  /* \u0426\u0432\u0435\u0442\u0430 \u0448\u0430\u043F\u043A\u0438. \u0412 \u0431\u0430\u0437\u0435 \u0448\u0430\u043F\u043A\u0430 \u2014 \u0442\u0430 \u0436\u0435 \u043F\u0430\u043D\u0435\u043B\u044C, \u0447\u0442\u043E \u0438 \u0431\u043E\u043A\u043E\u0432\u043E\u0435 \u043C\u0435\u043D\u044E; \u0441\u0442\u0438\u043B\u044C\n     \xAB\u0421\u0442\u0440\u043E\u0433\u0438\u0439\xBB \u0434\u0435\u043B\u0430\u0435\u0442 \u0435\u0451 \u0442\u0451\u043C\u043D\u043E\u0439, \u043D\u0435 \u0442\u0440\u043E\u0433\u0430\u044F --panel. \u0421\u0441\u044B\u043B\u043A\u0438 \u043D\u0430 \u0442\u043E\u043A\u0435\u043D\u044B\n     \u0432\u044B\u0447\u0438\u0441\u043B\u044F\u044E\u0442\u0441\u044F \u043D\u0430 :root, \u043F\u043E\u044D\u0442\u043E\u043C\u0443 \u0441\u043B\u0435\u0434\u0443\u044E\u0442 \u0438 \u0437\u0430 \u0442\u0451\u043C\u043D\u043E\u0439 \u0442\u0435\u043C\u043E\u0439, \u0438 \u0437\u0430 \u0441\u0442\u0438\u043B\u0435\u043C. */\n  --bar-bg: var(--panel);\n  --bar-text: var(--text);\n  --bar-text-soft: var(--text-soft);\n  --bar-hover: var(--hover);\n  --bar-border: var(--border);\n}\n\n/* \u0422\u0451\u043C\u043D\u0430\u044F \u0442\u0435\u043C\u0430 \u0438\u0434\u0451\u0442 \u043F\u043E \u0441\u0438\u0441\u0442\u0435\u043C\u043D\u043E\u0439 \u043D\u0430\u0441\u0442\u0440\u043E\u0439\u043A\u0435: \u043F\u0440\u0438\u043B\u043E\u0436\u0435\u043D\u0438\u0435 \u043E\u0442\u043A\u0440\u044B\u0432\u0430\u044E\u0442 \u0438\u0437 \u0418\u0441\u043A\u0440\u044B, \u0438\n   \u0441\u043E\u0431\u0441\u0442\u0432\u0435\u043D\u043D\u043E\u0433\u043E \u043F\u0435\u0440\u0435\u043A\u043B\u044E\u0447\u0430\u0442\u0435\u043B\u044F \u0443 \u043D\u0435\u0433\u043E \u043D\u0435\u0442 \u2014 \u0440\u0430\u0441\u0445\u043E\u0436\u0434\u0435\u043D\u0438\u0435 \u0441 \u043E\u043A\u043D\u043E\u043C \u0432\u043E\u043A\u0440\u0443\u0433 \u0447\u0438\u0442\u0430\u043B\u043E\u0441\u044C\n   \u0431\u044B \u043A\u0430\u043A \u0447\u0443\u0436\u0430\u044F \u0432\u043A\u043B\u0430\u0434\u043A\u0430. */\n@media (prefers-color-scheme: dark) {\n  :root {\n    --bg: #1d1d1c;\n    --panel: #191818;\n    --surface: #2b2a29;\n    --surface-sunken: #232221;\n\n    --text: #ffffff;\n    --text-soft: #bfbfbf;\n    --text-muted: #858585;\n\n    --border: rgb(232 224 217 / 12%);\n    --border-strong: rgb(241 239 237 / 22%);\n    --hover: rgb(170 165 160 / 10%);\n\n    --accent: #f4cd74;\n    --accent-hover: #eaba4d;\n    --accent-contrast: #1d1d1c;\n    --accent-soft: rgb(199 93 7 / 22%);\n    --accent-border: rgb(244 205 116 / 35%);\n\n    --success: #3dd2a8;\n    --success-soft: rgb(61 210 168 / 12%);\n    --danger: #ff4848;\n    --danger-soft: rgb(255 72 72 / 12%);\n    --danger-border: rgb(255 72 72 / 28%);\n\n    --shadow: 0 1px 2px rgb(0 0 0 / 20%), 0 4px 16px rgb(0 0 0 / 24%);\n  }\n}\n\n/* \u2500\u2500 \u0421\u0442\u0438\u043B\u0438 \u043E\u0444\u043E\u0440\u043C\u043B\u0435\u043D\u0438\u044F \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500 */\n\n/* \u0421\u0442\u0438\u043B\u044C \u2014 \u0430\u0442\u0440\u0438\u0431\u0443\u0442 data-style \u043D\u0430 <html>, \u043A\u043E\u0442\u043E\u0440\u044B\u0439 \u0441\u0442\u0430\u0432\u0438\u0442 appPage. \u0411\u043B\u043E\u043A \u0441\u0442\u0438\u043B\u044F\n   \u043F\u0435\u0440\u0435\u043E\u043F\u0440\u0435\u0434\u0435\u043B\u044F\u0435\u0442 \u0442\u043E\u043B\u044C\u043A\u043E \u0442\u043E\u043A\u0435\u043D\u044B: \u043A\u043E\u043C\u043F\u043E\u043D\u0435\u043D\u0442\u044B \u043D\u0438\u0436\u0435 \u043E\u0434\u043D\u0438 \u043D\u0430 \u0432\u0441\u0435 \u0441\u0442\u0438\u043B\u0438.\n\n   \u0421\u0435\u043B\u0435\u043A\u0442\u043E\u0440 :root[data-style=\u2026] \u0441\u0438\u043B\u044C\u043D\u0435\u0435 \u0442\u0451\u043C\u043D\u043E\u0433\u043E :root \u0432\u043D\u0443\u0442\u0440\u0438 @media, \u043F\u043E\u044D\u0442\u043E\u043C\u0443\n   \u0442\u0451\u043C\u043D\u044B\u0439 \u0431\u043B\u043E\u043A \u0441\u0442\u0438\u043B\u044F \u043E\u0431\u044F\u0437\u0430\u043D \u043F\u0435\u0440\u0435\u043E\u043F\u0440\u0435\u0434\u0435\u043B\u044F\u0442\u044C \u0412\u0421\u0415 \u0442\u043E\u043A\u0435\u043D\u044B \u0441\u0432\u0435\u0442\u043B\u043E\u0433\u043E \u0431\u043B\u043E\u043A\u0430 \u0442\u043E\u0433\u043E \u0436\u0435\n   \u0441\u0442\u0438\u043B\u044F: \u043F\u0440\u043E\u043F\u0443\u0449\u0435\u043D\u043D\u044B\u0439 \u0442\u043E\u043A\u0435\u043D \u043E\u0441\u0442\u0430\u043B\u0441\u044F \u0431\u044B \u0441\u0432\u0435\u0442\u043B\u044B\u043C \u043D\u0430 \u0442\u0451\u043C\u043D\u043E\u043C \u0444\u043E\u043D\u0435. \u041F\u0430\u0440\u0438\u0442\u0435\u0442\n   \u043D\u0430\u0431\u043E\u0440\u043E\u0432 \u0441\u0432\u0435\u0440\u044F\u0435\u0442 \u0442\u0435\u0441\u0442 SDK.\n\n   \u041A\u043E\u043D\u0442\u0440\u0430\u0441\u0442 (WCAG, \u0432\u044B\u0447\u0438\u0441\u043B\u0435\u043D \u043F\u043E \u0444\u043E\u0440\u043C\u0443\u043B\u0435 \u043E\u0442\u043D\u043E\u0441\u0438\u0442\u0435\u043B\u044C\u043D\u043E\u0439 \u044F\u0440\u043A\u043E\u0441\u0442\u0438), \u0432\u0441\u0435 \u2265 4.5:1:\n   strict, \u0441\u0432\u0435\u0442\u043B\u0430\u044F:  --accent #2f5d8a / --accent-contrast #ffffff   6.88\n                     --accent-hover #244a70 / #ffffff               9.18\n                     --bar-text #e8edf3 / --bar-bg #1f2a37         12.35\n                     --bar-text-soft #aab6c3 / --bar-bg #1f2a37     7.05\n                     --text #1b2430 / --bg #f4f6f8                 14.45\n   strict, \u0442\u0451\u043C\u043D\u0430\u044F:   --accent #7fb0e0 / --accent-contrast #0f151b   8.04\n                     --accent-hover #9cc3ea / #0f151b               9.98\n                     --bar-text #e8edf3 / --bar-bg #0f151b         15.60\n                     --bar-text-soft #aab6c3 / --bar-bg #0f151b     8.91\n                     --text #e8edf3 / --bg #141a21                 14.87\n   showcase, \u0441\u0432\u0435\u0442\u043B\u0430\u044F: --accent #c2461d / --accent-contrast #ffffff  5.01\n                     --accent-hover #a63a15 / #ffffff               6.49\n                     --text #2a1a0f / \u0448\u0430\u043F\u043A\u0430 #fff8ee                15.89\n                     --text-soft #7a5a44 / \u0448\u0430\u043F\u043A\u0430 #fff8ee            5.90\n                     --accent #c2461d / --bg #fff8ee (\u0441\u0441\u044B\u043B\u043A\u0430)       4.76\n   showcase, \u0442\u0451\u043C\u043D\u0430\u044F: --accent #ff9a6b / --accent-contrast #1f1712   8.48\n                     --accent-hover #ffb28e / #1f1712              10.10\n                     --text #fbeee0 / \u0448\u0430\u043F\u043A\u0430 #1f1712                15.47\n                     --text-soft #d2b8a3 / \u0448\u0430\u043F\u043A\u0430 #1f1712            9.35 */\n\n/* \xAB\u0421\u0442\u0440\u043E\u0433\u0438\u0439\xBB: \u043F\u043B\u043E\u0442\u043D\u044B\u0439, \u0434\u043B\u044F \u0443\u0447\u0451\u0442\u0430 \u0438 \u043E\u0442\u0447\u0451\u0442\u043E\u0432 \u2014 \u0445\u043E\u043B\u043E\u0434\u043D\u044B\u0439 \u0441\u0435\u0440\u043E-\u0441\u0438\u043D\u0438\u0439, \u043C\u0435\u043B\u043A\u0438\u0439\n   \u0440\u0430\u0434\u0438\u0443\u0441, \u0442\u0451\u043C\u043D\u0430\u044F \u0448\u0430\u043F\u043A\u0430. */\n:root[data-style="strict"] {\n  --bg: #f4f6f8;\n  --panel: #eef1f4;\n  --surface: #ffffff;\n  --surface-sunken: #f7f9fb;\n\n  --text: #1b2430;\n  --text-soft: #556270;\n  --text-muted: #7d8a98;\n\n  --border: rgb(27 36 48 / 12%);\n  --border-strong: rgb(27 36 48 / 22%);\n  --hover: rgb(47 93 138 / 8%);\n\n  --accent: #2f5d8a;\n  --accent-hover: #244a70;\n  --accent-contrast: #ffffff;\n  --accent-soft: rgb(47 93 138 / 12%);\n  --accent-border: rgb(47 93 138 / 35%);\n\n  --radius: 4px;\n  --radius-sm: 3px;\n  --font: 13px/1.45 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;\n\n  --bar-bg: #1f2a37;\n  --bar-text: #e8edf3;\n  --bar-text-soft: #aab6c3;\n  --bar-hover: rgb(232 237 243 / 10%);\n  --bar-border: rgb(232 237 243 / 22%);\n}\n\n/* \xAB\u0412\u0438\u0442\u0440\u0438\u043D\u0430\xBB: \u043A\u0440\u0443\u043F\u043D\u044B\u0439, \u0434\u043B\u044F \u043A\u043B\u0438\u0435\u043D\u0442\u043E\u0432 \u2014 \u0441\u0432\u0435\u0442\u043B\u044B\u0439 \u0442\u0451\u043F\u043B\u044B\u0439 \u0444\u043E\u043D, \u043A\u0440\u0443\u043F\u043D\u044B\u0439 \u043A\u0435\u0433\u043B\u044C,\n   \u0431\u043E\u043B\u044C\u0448\u043E\u0439 \u0440\u0430\u0434\u0438\u0443\u0441, \u0437\u0430\u0441\u0435\u0447\u043A\u0438 \u0432 \u0437\u0430\u0433\u043E\u043B\u043E\u0432\u043A\u0430\u0445, \u043A\u043E\u0440\u0430\u043B\u043B\u043E\u0432\u044B\u0439 \u0430\u043A\u0446\u0435\u043D\u0442. */\n:root[data-style="showcase"] {\n  --bg: #fff8ee;\n  --panel: #fff8ee;\n  --surface: #ffffff;\n  --surface-sunken: #fdf1e2;\n\n  --text: #2a1a0f;\n  --text-soft: #7a5a44;\n  --text-muted: #a88c77;\n\n  --border: rgb(122 70 30 / 14%);\n  --border-strong: rgb(122 70 30 / 26%);\n  --hover: rgb(194 70 29 / 8%);\n\n  --accent: #c2461d;\n  --accent-hover: #a63a15;\n  --accent-contrast: #ffffff;\n  --accent-soft: rgb(224 88 43 / 14%);\n  --accent-border: rgb(194 70 29 / 35%);\n\n  --radius: 16px;\n  --radius-sm: 12px;\n  --font: 15px/1.6 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;\n  --font-display: Georgia, "Times New Roman", serif;\n}\n\n@media (prefers-color-scheme: dark) {\n  :root[data-style="strict"] {\n    --bg: #141a21;\n    --panel: #10161c;\n    --surface: #1c242e;\n    --surface-sunken: #182028;\n\n    --text: #e8edf3;\n    --text-soft: #aab6c3;\n    --text-muted: #7d8a98;\n\n    --border: rgb(232 237 243 / 12%);\n    --border-strong: rgb(232 237 243 / 22%);\n    --hover: rgb(170 182 195 / 10%);\n\n    --accent: #7fb0e0;\n    --accent-hover: #9cc3ea;\n    --accent-contrast: #0f151b;\n    --accent-soft: rgb(127 176 224 / 16%);\n    --accent-border: rgb(127 176 224 / 35%);\n\n    --radius: 4px;\n    --radius-sm: 3px;\n    --font: 13px/1.45 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;\n\n    --bar-bg: #0f151b;\n    --bar-text: #e8edf3;\n    --bar-text-soft: #aab6c3;\n    --bar-hover: rgb(232 237 243 / 10%);\n    --bar-border: rgb(232 237 243 / 20%);\n  }\n\n  :root[data-style="showcase"] {\n    --bg: #1f1712;\n    --panel: #1f1712;\n    --surface: #2a2019;\n    --surface-sunken: #251b15;\n\n    --text: #fbeee0;\n    --text-soft: #d2b8a3;\n    --text-muted: #a08a78;\n\n    --border: rgb(251 238 224 / 12%);\n    --border-strong: rgb(251 238 224 / 22%);\n    --hover: rgb(255 154 107 / 10%);\n\n    --accent: #ff9a6b;\n    --accent-hover: #ffb28e;\n    --accent-contrast: #1f1712;\n    --accent-soft: rgb(255 154 107 / 16%);\n    --accent-border: rgb(255 154 107 / 35%);\n\n    --radius: 16px;\n    --radius-sm: 12px;\n    --font: 15px/1.6 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;\n    --font-display: Georgia, "Times New Roman", serif;\n  }\n}\n\n/* \u0417\u0430\u0441\u0435\u0447\u043A\u0438 \u0442\u043E\u043B\u044C\u043A\u043E \u0443 \u0437\u0430\u0433\u043E\u043B\u043E\u0432\u043A\u043E\u0432 \xAB\u0412\u0438\u0442\u0440\u0438\u043D\u044B\xBB: \u0442\u043E\u043A\u0435\u043D \u0437\u0430\u0434\u0430\u043D \u043B\u0438\u0448\u044C \u0435\u0451 \u0431\u043B\u043E\u043A\u0430\u043C\u0438, \u0438\n   \u043F\u0440\u0430\u0432\u0438\u043B\u043E \u043E\u0433\u0440\u0430\u043D\u0438\u0447\u0435\u043D\u043E \u0441\u0442\u0438\u043B\u0435\u043C, \u0447\u0442\u043E\u0431\u044B \u043E\u0441\u0442\u0430\u043B\u044C\u043D\u044B\u0435 \u0437\u0430\u0433\u043E\u043B\u043E\u0432\u043A\u0438 \u043D\u0430\u0441\u043B\u0435\u0434\u043E\u0432\u0430\u043B\u0438 \u0448\u0440\u0438\u0444\u0442. */\n:root[data-style="showcase"] :is(h1, h2, .app-bar__title) {\n  font-family: var(--font-display);\n}\n\n* {\n  box-sizing: border-box;\n}\n\nbody {\n  font: var(--font);\n  margin: 0;\n  color: var(--text);\n  background: var(--bg);\n}\n\n/* [hidden] \u043E\u0431\u044F\u0437\u0430\u043D \u043F\u043E\u0431\u0435\u0436\u0434\u0430\u0442\u044C \u043B\u044E\u0431\u043E\u0439 display \u044D\u0442\u043E\u0433\u043E \u0444\u0430\u0439\u043B\u0430: \u043F\u0440\u0430\u0432\u0438\u043B\u043E \u0431\u0440\u0430\u0443\u0437\u0435\u0440\u0430\n   \u0430\u0432\u0442\u043E\u0440\u0441\u043A\u043E\u043C\u0443 \u043F\u0440\u043E\u0438\u0433\u0440\u044B\u0432\u0430\u0435\u0442, \u0438 \u0441\u043A\u0440\u044B\u0442\u044B\u0439 \u044D\u043B\u0435\u043C\u0435\u043D\u0442 \u0441 \u0441\u043E\u0431\u0441\u0442\u0432\u0435\u043D\u043D\u044B\u043C display \u043E\u0441\u0442\u0430\u0451\u0442\u0441\u044F \u043D\u0430\n   \u044D\u043A\u0440\u0430\u043D\u0435. */\n[hidden] {\n  display: none !important;\n}\n\n/* \u2500\u2500 \u041A\u0430\u0440\u043A\u0430\u0441 \u044D\u043A\u0440\u0430\u043D\u0430 \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500 */\n\n/* \u0428\u0430\u043F\u043A\u0430 \u043B\u0438\u043F\u043A\u0430\u044F: \u0440\u0430\u0431\u043E\u0447\u0438\u0439 \u0441\u043F\u0438\u0441\u043E\u043A \u043E\u0431\u044B\u0447\u043D\u043E \u0434\u043B\u0438\u043D\u043D\u0435\u0435 \u044D\u043A\u0440\u0430\u043D\u0430, \u0438 \u0431\u0435\u0437 \u043D\u0435\u0451 \u043F\u0435\u0440\u0435\u0445\u043E\u0434 \u0432\n   \u0441\u043E\u0441\u0435\u0434\u043D\u0438\u0439 \u0440\u0430\u0437\u0434\u0435\u043B \u0442\u0440\u0435\u0431\u0443\u0435\u0442 \u043F\u0440\u043E\u043A\u0440\u0443\u0442\u043A\u0438 \u0432 \u043D\u0430\u0447\u0430\u043B\u043E. */\n.app-bar {\n  position: sticky;\n  top: 0;\n  z-index: 5;\n  display: flex;\n  flex-wrap: wrap;\n  align-items: center;\n  gap: 12px 14px;\n  padding: 14px 24px;\n  background: var(--bar-bg);\n  border-bottom: 1px solid var(--border);\n  /* \u0412\u043D\u0443\u0442\u0440\u0438 \u0448\u0430\u043F\u043A\u0438 \u0442\u0435\u043A\u0441\u0442\u043E\u0432\u044B\u0435 \u0442\u043E\u043A\u0435\u043D\u044B \u043F\u0435\u0440\u0435\u043D\u0430\u0437\u043D\u0430\u0447\u0435\u043D\u044B \u043D\u0430 \u0442\u043E\u043A\u0435\u043D\u044B \u0448\u0430\u043F\u043A\u0438: \u0431\u0440\u0435\u043D\u0434,\n     \u043D\u0430\u0437\u0432\u0430\u043D\u0438\u0435, \u043D\u0430\u0432\u0438\u0433\u0430\u0446\u0438\u044F \u0438 \u0437\u0440\u0438\u0442\u0435\u043B\u044C \u0447\u0438\u0442\u0430\u044E\u0442\u0441\u044F \u0438 \u043D\u0430 \u0442\u0451\u043C\u043D\u043E\u0439 \u0448\u0430\u043F\u043A\u0435 \xAB\u0421\u0442\u0440\u043E\u0433\u043E\u0433\u043E\xBB;\n     \u0433\u0440\u0430\u043D\u0438\u0446\u0430 \u2014 \u0442\u043E\u0436\u0435, \u0438\u043D\u0430\u0447\u0435 \u043E\u0431\u0432\u043E\u0434\u043A\u0430 \u0442\u0435\u043A\u0443\u0449\u0435\u0433\u043E \u043F\u0443\u043D\u043A\u0442\u0430 \u043D\u0430\u0432\u0438\u0433\u0430\u0446\u0438\u0438 \u043D\u0430 \u043D\u0435\u0439 \u043F\u0440\u043E\u043F\u0430\u0434\u0430\u0435\u0442. */\n  --text: var(--bar-text);\n  --text-soft: var(--bar-text-soft);\n  --hover: var(--bar-hover);\n  --border: var(--bar-border);\n  color: var(--text);\n}\n\n/* \u0411\u0440\u0435\u043D\u0434 \u0432\u0435\u0434\u0451\u0442 \u0432 \u0440\u0430\u0437\u0434\u0435\u043B \u043F\u0440\u0438\u043B\u043E\u0436\u0435\u043D\u0438\u0439 \u0418\u0441\u043A\u0440\u044B \u2014 \u0434\u043E\u0440\u043E\u0433\u0430 \u043D\u0430\u0437\u0430\u0434 \u0438\u0437 \u043E\u0442\u043A\u0440\u044B\u0442\u043E\u0433\u043E\n   \u043F\u0440\u0438\u043B\u043E\u0436\u0435\u043D\u0438\u044F. \u0417\u043D\u0430\u043A \u0440\u0438\u0441\u0443\u0435\u0442 inline SVG, \u0446\u0432\u0435\u0442\u0430 \u2014 \u043A\u043B\u0430\u0441\u0441\u044B \u043D\u0438\u0436\u0435: \u0430\u0442\u0440\u0438\u0431\u0443\u0442 style\n   \u043F\u043E\u043B\u0438\u0442\u0438\u043A\u0430 \u0441\u043E\u0434\u0435\u0440\u0436\u0438\u043C\u043E\u0433\u043E \u0437\u0430\u043F\u0440\u0435\u0449\u0430\u0435\u0442. */\n.app-bar__brand {\n  display: inline-flex;\n  align-items: center;\n  gap: 7px;\n  padding: 3px 8px 3px 4px;\n  margin-left: -4px;\n  border-radius: var(--radius-sm);\n  font-size: 13px;\n  font-weight: 600;\n  color: var(--text-soft);\n  text-decoration: none;\n  white-space: nowrap;\n}\n\na.app-bar__brand:hover {\n  color: var(--text);\n  background: var(--hover);\n}\n\n.app-bar__brand b {\n  color: var(--text);\n  font-weight: 650;\n}\n\n.app-bar__logo {\n  flex: none;\n}\n\n.app-bar__logo-bg {\n  fill: var(--accent);\n}\n\n.app-bar__logo-spark {\n  fill: var(--accent-contrast);\n}\n\n.app-bar__sep {\n  color: var(--text-muted);\n}\n\n.app-bar__title {\n  margin: 0;\n  font-size: 17px;\n  font-weight: 600;\n  letter-spacing: -0.01em;\n  min-width: 0;\n}\n\n.app-bar__spacer {\n  flex: 1 1 auto;\n}\n\n/* \u0417\u0440\u0438\u0442\u0435\u043B\u044C: \u043A\u0442\u043E \u0441\u043C\u043E\u0442\u0440\u0438\u0442 \u043F\u0440\u0438\u043B\u043E\u0436\u0435\u043D\u0438\u0435. \u0422\u043E\u043B\u044C\u043A\u043E \u043F\u043E\u043A\u0430\u0437 \u2014 \u0434\u043E\u0441\u0442\u0443\u043F \u0440\u0435\u0448\u0430\u0435\u0442 JWT. */\n.app-bar__viewer {\n  display: inline-flex;\n  align-items: center;\n  gap: 8px;\n  min-width: 0;\n  font-size: 13px;\n  color: var(--text-soft);\n}\n\n/* \u0414\u043B\u0438\u043D\u043D\u043E\u0435 \u0438\u043C\u044F \u043E\u0431\u0440\u0435\u0437\u0430\u0435\u0442\u0441\u044F \u043C\u043D\u043E\u0433\u043E\u0442\u043E\u0447\u0438\u0435\u043C, \u0430 \u043D\u0435 \u0440\u0430\u0441\u043F\u0438\u0440\u0430\u0435\u0442 \u0448\u0430\u043F\u043A\u0443 \u0448\u0438\u0440\u0435 \u043E\u043A\u043D\u0430. */\n.app-bar__viewer-name {\n  min-width: 0;\n  overflow: hidden;\n  text-overflow: ellipsis;\n  white-space: nowrap;\n}\n\n.app-bar__avatar {\n  display: inline-grid;\n  place-items: center;\n  width: 24px;\n  height: 24px;\n  border-radius: 50%;\n  font-size: 11px;\n  font-weight: 600;\n  color: var(--text);\n  background: var(--accent-soft);\n  border: 1px solid var(--accent-border);\n  flex: none;\n}\n\n/* \u041D\u0430 \u0443\u0437\u043A\u043E\u0439 \u0448\u0438\u0440\u0438\u043D\u0435 \u0431\u0440\u0435\u043D\u0434, \u043D\u0430\u0432\u0438\u0433\u0430\u0446\u0438\u044F \u0438 \u0437\u0440\u0438\u0442\u0435\u043B\u044C \u043E\u0441\u0442\u0430\u044E\u0442\u0441\u044F \u043F\u0435\u0440\u0432\u043E\u0439 \u0441\u0442\u0440\u043E\u043A\u043E\u0439, \u0430\n   \u043D\u0430\u0437\u0432\u0430\u043D\u0438\u0435 \u0443\u0445\u043E\u0434\u0438\u0442 \u0432\u0442\u043E\u0440\u043E\u0439 \u0432\u043E \u0432\u0441\u044E \u0448\u0438\u0440\u0438\u043D\u0443. */\n@media (max-width: 560px) {\n  .app-bar__sep {\n    display: none;\n  }\n\n  .app-bar__title {\n    order: 1;\n    flex: 1 0 100%;\n  }\n\n  /* \u041E\u0441\u0442\u0430\u0451\u0442\u0441\u044F \u0430\u0432\u0430\u0442\u0430\u0440; \u0438\u043C\u044F \u0441\u043A\u0440\u044B\u0442\u043E \u0442\u043E\u043B\u044C\u043A\u043E \u0432\u0438\u0437\u0443\u0430\u043B\u044C\u043D\u043E \u2014 \u043F\u0440\u043E\u0433\u0440\u0430\u043C\u043C\u0430 \u0447\u0442\u0435\u043D\u0438\u044F \u044D\u043A\u0440\u0430\u043D\u0430\n     \u0435\u0433\u043E \u0447\u0438\u0442\u0430\u0435\u0442, \u0430 \u043C\u044B\u0448\u044C \u0432\u0438\u0434\u0438\u0442 \u043F\u043E\u0434\u0441\u043A\u0430\u0437\u043A\u0443 title. */\n  .app-bar__viewer-name {\n    position: absolute;\n    width: 1px;\n    height: 1px;\n    overflow: hidden;\n    clip-path: inset(50%);\n    white-space: nowrap;\n  }\n}\n\n/* \u041F\u043E\u043B\u043E\u0441\u0430 \u0441\u043E\u0434\u0435\u0440\u0436\u0438\u043C\u043E\u0433\u043E \u0437\u0430\u0434\u0430\u0451\u0442\u0441\u044F \u044D\u043B\u0435\u043C\u0435\u043D\u0442\u043E\u043C, \u0430 \u043D\u0435 \u043A\u043B\u0430\u0441\u0441\u043E\u043C: \u044D\u043A\u0440\u0430\u043D \u0431\u0435\u0437 \u0435\u0434\u0438\u043D\u043E\u0433\u043E\n   \u043A\u043B\u0430\u0441\u0441\u0430 \u043E\u0431\u044F\u0437\u0430\u043D \u0431\u044B\u0442\u044C \u0441\u0432\u0451\u0440\u0441\u0442\u0430\u043D. .page \u2014 \u0442\u043E \u0436\u0435 \u0441\u0430\u043C\u043E\u0435 \u044F\u0432\u043D\u043E, \u0434\u043B\u044F \u0440\u0430\u0437\u043C\u0435\u0442\u043A\u0438, \u0433\u0434\u0435\n   main \u0437\u0430\u043D\u044F\u0442 \u0434\u0440\u0443\u0433\u0438\u043C. */\nmain,\n.page {\n  max-width: var(--page-width);\n  margin: 0 auto;\n  padding: 24px;\n  display: flex;\n  flex-direction: column;\n  gap: 16px;\n}\n\n/* \u0421\u043F\u0438\u0441\u043E\u043A \u0432\u043E \u0432\u0441\u044E \u0448\u0438\u0440\u0438\u043D\u0443 \u043E\u043A\u043D\u0430: \u0432\u043E\u0441\u0435\u043C\u044C \u043A\u043E\u043B\u043E\u043D\u043E\u043A \u0432 1180 \u043F\u0438\u043A\u0441\u0435\u043B\u044F\u0445 \u0441\u0436\u0438\u043C\u0430\u044E\u0442 \u0442\u0435\u043A\u0441\u0442\u043E\u0432\u044B\u0435\n   \u0434\u043E \u043D\u0435\u0443\u0437\u043D\u0430\u0432\u0430\u0435\u043C\u043E\u0441\u0442\u0438, \u043F\u0440\u0438 \u0442\u043E\u043C \u0447\u0442\u043E \u043C\u0435\u0441\u0442\u043E \u043D\u0430 \u043C\u043E\u043D\u0438\u0442\u043E\u0440\u0435 \u0435\u0441\u0442\u044C. */\n.page--wide {\n  max-width: none;\n}\n\nmain > h1,\n.page > h1 {\n  margin: 0;\n  font-size: 21px;\n  font-weight: 600;\n  letter-spacing: -0.01em;\n}\n\nmain > h2,\n.page > h2 {\n  margin: 8px 0 0;\n  font-size: 15px;\n  font-weight: 600;\n}\n\n/* \u041C\u0435\u0440\u0430 \u0441\u0442\u0440\u043E\u043A\u0438: \u043D\u0430 \u0448\u0438\u0440\u043E\u043A\u043E\u043C \u043C\u043E\u043D\u0438\u0442\u043E\u0440\u0435 \u0441\u0442\u0440\u043E\u043A\u0430 \u0432 200 \u0441\u0438\u043C\u0432\u043E\u043B\u043E\u0432 \u0442\u0435\u0440\u044F\u0435\u0442\u0441\u044F \u043F\u0440\u0438 \u0432\u043E\u0437\u0432\u0440\u0430\u0442\u0435\n   \u043A \u043D\u0430\u0447\u0430\u043B\u0443. \u041E\u0433\u0440\u0430\u043D\u0438\u0447\u0435\u043D\u0438\u0435 \u0431\u0435\u0440\u0443\u0442 \u0442\u043E\u043B\u044C\u043A\u043E \u0430\u0431\u0437\u0430\u0446\u044B \u0431\u0435\u0437 \u043A\u043B\u0430\u0441\u0441\u0430 \u2014 \u043A\u043B\u0430\u0441\u0441\u043E\u043C \u0440\u0430\u0437\u043C\u0435\u0447\u0430\u044E\u0442 \u0438\n   \u0441\u0442\u0440\u043E\u043A\u0443 \u043A\u043D\u043E\u043F\u043E\u043A, \u0438 \u0441\u0442\u0440\u043E\u043A\u0443 \u0441\u043E\u0441\u0442\u043E\u044F\u043D\u0438\u044F, \u0430 \u0438\u043C \u0448\u0438\u0440\u0438\u043D\u0430 \u043D\u0443\u0436\u043D\u0430 \u0441\u0432\u043E\u044F. */\nmain > p:not([class]),\n.page > p:not([class]),\n.hint {\n  max-width: 70ch;\n}\n\n/* \u041F\u043E\u044F\u0441\u043D\u0435\u043D\u0438\u0435 \u043A \u044D\u043A\u0440\u0430\u043D\u0443: \u0442\u043E\u043D \u043D\u0438\u0436\u0435 \u0434\u0430\u043D\u043D\u044B\u0445, \u0438\u043D\u0430\u0447\u0435 \u0441\u043F\u043E\u0440\u0438\u0442 \u0441 \u043D\u0438\u043C\u0438 \u0437\u0430 \u0432\u043D\u0438\u043C\u0430\u043D\u0438\u0435. */\n.hint {\n  color: var(--text-soft);\n  margin: 0;\n}\n\n/* \u2500\u2500 \u0421\u0441\u044B\u043B\u043A\u0438 \u0438 \u043D\u0430\u0432\u0438\u0433\u0430\u0446\u0438\u044F \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500 */\n\na {\n  color: var(--accent);\n  text-decoration-color: var(--accent-border);\n  text-underline-offset: 3px;\n}\n\na:hover {\n  color: var(--accent-hover);\n}\n\n.nav {\n  display: flex;\n  flex-wrap: wrap;\n  gap: 8px;\n  margin: 0;\n}\n\n.nav a {\n  padding: 5px 11px;\n  border-radius: 999px;\n  color: var(--text-soft);\n  text-decoration: none;\n  border: 1px solid transparent;\n}\n\n.nav a:hover,\n.nav a[aria-current="page"] {\n  color: var(--text);\n  background: var(--hover);\n  border-color: var(--border);\n}\n\n.nav a[aria-current="page"] {\n  font-weight: 600;\n}\n\n/* \u2500\u2500 \u041A\u0430\u0440\u0442\u043E\u0447\u043A\u0430 \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500 */\n\n.card {\n  background: var(--surface);\n  border: 1px solid var(--border);\n  border-radius: var(--radius);\n  box-shadow: var(--shadow);\n}\n\n.card--pad {\n  padding: 16px;\n}\n\n/* \u041A\u0430\u0440\u0442\u043E\u0447\u043A\u0430 \u043F\u043E\u0434 \u0442\u0430\u0431\u043B\u0438\u0446\u0443 \xAB\u043F\u043E\u0434\u043F\u0438\u0441\u044C \u2014 \u0447\u0438\u0441\u043B\u043E\xBB: \u0432\u043E \u0432\u0441\u044E \u0448\u0438\u0440\u0438\u043D\u0443 \u0441\u0442\u0440\u0430\u043D\u0438\u0446\u044B \u043E\u043D\u0430 \u0432\u044B\u0433\u043B\u044F\u0434\u0438\u0442\n   \u043F\u0443\u0441\u0442\u043E\u0439, \u043F\u043E\u0442\u043E\u043C\u0443 \u0447\u0442\u043E \u0434\u0430\u043D\u043D\u044B\u0445 \u0432 \u043D\u0435\u0439 \u0434\u0432\u0430 \u0441\u0442\u043E\u043B\u0431\u0446\u0430. */\n.card--narrow {\n  max-width: 560px;\n}\n\n/* \u2500\u2500 \u041A\u043D\u043E\u043F\u043A\u0438 \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500 */\n\n/* \u0422\u0440\u0438 \u0440\u043E\u043B\u0438: \u043E\u0431\u044B\u0447\u043D\u043E\u0435 \u0434\u0435\u0439\u0441\u0442\u0432\u0438\u0435 (\u043F\u043E \u0443\u043C\u043E\u043B\u0447\u0430\u043D\u0438\u044E), \u0433\u043B\u0430\u0432\u043D\u043E\u0435 \u0434\u0435\u0439\u0441\u0442\u0432\u0438\u0435 \u044D\u043A\u0440\u0430\u043D\u0430\n   (.btn-primary) \u0438 \u0440\u0430\u0437\u0440\u0443\u0448\u0438\u0442\u0435\u043B\u044C\u043D\u043E\u0435 (.btn-danger). \u0427\u0435\u0442\u0432\u0451\u0440\u0442\u043E\u0439 \u0440\u043E\u043B\u0438 \u043D\u0435\u0442 \u043D\u0430\u043C\u0435\u0440\u0435\u043D\u043D\u043E \u2014\n   \u044D\u043A\u0440\u0430\u043D, \u0433\u0434\u0435 \u0432\u044B\u0434\u0435\u043B\u0435\u043D\u044B \u0432\u0441\u0435 \u043A\u043D\u043E\u043F\u043A\u0438, \u043D\u0435 \u0432\u044B\u0434\u0435\u043B\u044F\u0435\u0442 \u043D\u0438 \u043E\u0434\u043D\u043E\u0439. */\nbutton {\n  display: inline-flex;\n  align-items: center;\n  gap: 8px;\n  font: inherit;\n  font-weight: 500;\n  padding: 8px 16px;\n  border-radius: var(--radius-sm);\n  border: 1px solid var(--border-strong);\n  background: var(--surface);\n  color: var(--text);\n  cursor: pointer;\n  transition: background-color 0.12s ease, border-color 0.12s ease, opacity 0.12s ease;\n}\n\nbutton:hover:not(:disabled) {\n  background: var(--hover);\n}\n\n/* \u0424\u043E\u043A\u0443\u0441 \u0432\u0438\u0434\u0435\u043D \u0442\u043E\u043B\u044C\u043A\u043E \u0441 \u043A\u043B\u0430\u0432\u0438\u0430\u0442\u0443\u0440\u044B: \u043A\u043E\u043B\u044C\u0446\u043E \u043F\u043E\u0441\u043B\u0435 \u043A\u0430\u0436\u0434\u043E\u0433\u043E \u043A\u043B\u0438\u043A\u0430 \u043C\u044B\u0448\u044C\u044E \u0447\u0438\u0442\u0430\u0435\u0442\u0441\u044F\n   \u043A\u0430\u043A \xAB\u044D\u043B\u0435\u043C\u0435\u043D\u0442 \u043E\u0441\u0442\u0430\u043B\u0441\u044F \u0430\u043A\u0442\u0438\u0432\u043D\u044B\u043C\xBB \u0438 \u0441\u0431\u0438\u0432\u0430\u0435\u0442 \u043F\u0440\u0438 \u0431\u044B\u0441\u0442\u0440\u043E\u0439 \u0440\u0430\u0431\u043E\u0442\u0435. */\nbutton:focus-visible,\na:focus-visible,\ninput:focus-visible,\nselect:focus-visible,\ntextarea:focus-visible,\n[tabindex]:focus-visible {\n  outline: 2px solid var(--accent);\n  outline-offset: 2px;\n}\n\nbutton:disabled {\n  opacity: 0.45;\n  cursor: not-allowed;\n}\n\n.btn-primary {\n  background: var(--accent);\n  border-color: var(--accent);\n  color: var(--accent-contrast);\n}\n\n.btn-primary:hover:not(:disabled) {\n  background: var(--accent-hover);\n  border-color: var(--accent-hover);\n}\n\n.btn-danger {\n  color: var(--danger);\n  border-color: var(--danger-border);\n  background: transparent;\n}\n\n.btn-danger:hover:not(:disabled) {\n  background: var(--danger-soft);\n}\n\n/* \u0414\u0435\u0439\u0441\u0442\u0432\u0438\u0435 \u0432\u043D\u0443\u0442\u0440\u0438 \u0441\u0442\u0440\u043E\u043A\u0438 \u0442\u0430\u0431\u043B\u0438\u0446\u044B: \u043C\u0435\u043D\u044C\u0448\u0435 \u043E\u0441\u043D\u043E\u0432\u043D\u043E\u0439 \u043A\u043D\u043E\u043F\u043A\u0438, \u0447\u0442\u043E\u0431\u044B \u043D\u0435 \u0441\u043F\u043E\u0440\u0438\u0442\u044C \u0441\n   \u0434\u0435\u0439\u0441\u0442\u0432\u0438\u0435\u043C \u0432\u0441\u0435\u0433\u043E \u044D\u043A\u0440\u0430\u043D\u0430. */\n.btn-row {\n  margin-left: 10px;\n  padding: 3px 10px;\n  font-size: 12.5px;\n  border-radius: 999px;\n}\n\n.actions {\n  display: flex;\n  flex-wrap: wrap;\n  gap: 10px;\n  margin: 0;\n}\n\n/* \u0412\u0435\u0440\u0442\u0438\u043A\u0430\u043B\u044C\u043D\u0430\u044F \u0441\u0442\u043E\u043F\u043A\u0430 \u0441 \u043E\u0434\u0438\u043D\u0430\u043A\u043E\u0432\u044B\u043C \u043F\u0440\u043E\u0441\u0432\u0435\u0442\u043E\u043C: \u0431\u0435\u0437 \u043D\u0435\u0451 \u0441\u043E\u0441\u0435\u0434\u043D\u0438\u0435 \u0431\u043B\u043E\u043A\u0438 \u0432\u043D\u0443\u0442\u0440\u0438\n   \u043A\u0430\u0440\u0442\u043E\u0447\u043A\u0438 \u0441\u043B\u0438\u043F\u0430\u044E\u0442\u0441\u044F, \u0430 \u0441\u043E\u0431\u0441\u0442\u0432\u0435\u043D\u043D\u044B\u0435 margin \u0443 \u043A\u0430\u0436\u0434\u043E\u0433\u043E \u0438\u0437 \u043D\u0438\u0445 \u0440\u0430\u0437\u044A\u0435\u0437\u0436\u0430\u044E\u0442\u0441\u044F \u043F\u043E\n   \u0437\u043D\u0430\u0447\u0435\u043D\u0438\u044F\u043C. */\n.stack {\n  display: flex;\n  flex-direction: column;\n  gap: 12px;\n}\n\n/* \u041F\u0430\u043D\u0435\u043B\u044C \u0434\u0435\u0439\u0441\u0442\u0432\u0438\u0439: \u043A\u043D\u043E\u043F\u043A\u0438 \u0438 \u0441\u0442\u0440\u043E\u043A\u0430 \u0441\u043E\u0441\u0442\u043E\u044F\u043D\u0438\u044F \u043E\u0434\u043D\u043E\u0439 \u0441\u0442\u0440\u043E\u043A\u043E\u0439. \u0421\u043E\u043E\u0431\u0449\u0435\u043D\u0438\u0435 \u0441\u0442\u043E\u0438\u0442\n   \u0441\u043F\u0440\u0430\u0432\u0430 \u043E\u0442 \u043A\u043D\u043E\u043F\u043E\u043A, \u0430 \u043D\u0435 \u043F\u043E\u0434 \u043D\u0438\u043C\u0438: \u043F\u043E\u0434 \u043A\u043D\u043E\u043F\u043A\u043E\u0439 \u043E\u043D\u043E \u043E\u0442\u043E\u0434\u0432\u0438\u0433\u0430\u0435\u0442 \u0441\u043E\u0434\u0435\u0440\u0436\u0438\u043C\u043E\u0435 \u0432\u043D\u0438\u0437\n   \u0440\u043E\u0432\u043D\u043E \u0432 \u0442\u043E\u0442 \u043C\u043E\u043C\u0435\u043D\u0442, \u043A\u043E\u0433\u0434\u0430 \u0447\u0435\u043B\u043E\u0432\u0435\u043A \u0446\u0435\u043B\u0438\u0442\u0441\u044F \u0432 \u0441\u043B\u0435\u0434\u0443\u044E\u0449\u0443\u044E \u0441\u0442\u0440\u043E\u043A\u0443 \u0441\u043F\u0438\u0441\u043A\u0430. \u041D\u0430\n   \u0443\u0437\u043A\u043E\u043C \u044D\u043A\u0440\u0430\u043D\u0435 \u0441\u0442\u0440\u043E\u043A\u0430 \u043F\u0435\u0440\u0435\u043D\u043E\u0441\u0438\u0442\u0441\u044F, \u0441\u043E\u043E\u0431\u0449\u0435\u043D\u0438\u0435 \u0443\u0445\u043E\u0434\u0438\u0442 \u043F\u043E\u0434 \u043A\u043D\u043E\u043F\u043A\u0438. */\n.toolbar {\n  display: flex;\n  flex-wrap: wrap;\n  align-items: center;\n  gap: 10px 14px;\n}\n\n.toolbar .actions {\n  flex: 0 0 auto;\n}\n\n/* \u041E\u0441\u0442\u0430\u0442\u043E\u043A \u0448\u0438\u0440\u0438\u043D\u044B \u043E\u0442\u0434\u0430\u0451\u0442\u0441\u044F \u0441\u043E\u043E\u0431\u0449\u0435\u043D\u0438\u044E; 320px \u2014 \u043F\u043E\u0440\u043E\u0433, \u043D\u0438\u0436\u0435 \u043A\u043E\u0442\u043E\u0440\u043E\u0433\u043E \u043E\u043D\u043E \u0443\u0436\u0435 \u043D\u0435\n   \u0447\u0438\u0442\u0430\u0435\u0442\u0441\u044F \u0432 \u0441\u0442\u0440\u043E\u043A\u0443 \u0438 \u0443\u0435\u0437\u0436\u0430\u0435\u0442 \u043D\u0430 \u0441\u043B\u0435\u0434\u0443\u044E\u0449\u0443\u044E. */\n.toolbar .status {\n  flex: 1 1 320px;\n  min-width: 0;\n}\n\n/* \u2500\u2500 \u0421\u0442\u0440\u043E\u043A\u0430 \u0441\u043E\u0441\u0442\u043E\u044F\u043D\u0438\u044F \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500 */\n\n/* \u0412\u044B\u0441\u043E\u0442\u0430 \u0434\u0435\u0440\u0436\u0438\u0442\u0441\u044F \u0432\u0441\u0435\u0433\u0434\u0430: \u043F\u043E\u044F\u0432\u043B\u0435\u043D\u0438\u0435 \u0441\u043E\u043E\u0431\u0449\u0435\u043D\u0438\u044F \u0434\u0451\u0440\u0433\u0430\u043B\u043E \u0431\u044B \u043A\u043D\u043E\u043F\u043A\u0438 \u0438 \u0442\u0430\u0431\u043B\u0438\u0446\u0443 \u0432\u043D\u0438\u0437\n   \u0440\u043E\u0432\u043D\u043E \u0432 \u0442\u043E\u0442 \u043C\u043E\u043C\u0435\u043D\u0442, \u043A\u043E\u0433\u0434\u0430 \u0447\u0435\u043B\u043E\u0432\u0435\u043A \u0446\u0435\u043B\u0438\u0442\u0441\u044F \u0432 \u043A\u043D\u043E\u043F\u043A\u0443. */\n.status {\n  min-height: 34px;\n  margin: 0;\n  display: flex;\n  align-items: center;\n  color: var(--text-soft);\n}\n\n.status--ok,\n.status--warn,\n.status--error {\n  padding: 6px 12px;\n  border-radius: var(--radius-sm);\n  border-left: 3px solid transparent;\n}\n\n/* \u0418\u0442\u043E\u0433 \u0434\u0435\u0439\u0441\u0442\u0432\u0438\u044F \u0438 \u043E\u0442\u043A\u0430\u0437 \u0440\u0430\u0437\u043B\u0438\u0447\u0430\u044E\u0442\u0441\u044F \u0446\u0432\u0435\u0442\u043E\u043C: \xAB\u0414\u043E\u0431\u0430\u0432\u043B\u0435\u043D\u043E \u0434\u043E\u043A\u0443\u043C\u0435\u043D\u0442\u043E\u0432: 12\xBB \u0442\u0435\u043C \u0436\u0435\n   \u043A\u0440\u0430\u0441\u043D\u044B\u043C, \u0447\u0442\u043E \u0438 \xAB\u0438\u0441\u0442\u043E\u0447\u043D\u0438\u043A \u043D\u0435\u0434\u043E\u0441\u0442\u0443\u043F\u0435\u043D\xBB, \u0447\u0438\u0442\u0430\u0435\u0442\u0441\u044F \u043A\u0430\u043A \u043E\u0448\u0438\u0431\u043A\u0430. */\n.status--ok {\n  color: var(--success);\n  background: var(--success-soft);\n  border-left-color: var(--success);\n}\n\n/* \u0427\u0430\u0441\u0442\u0438\u0447\u043D\u044B\u0439 \u0440\u0435\u0437\u0443\u043B\u044C\u0442\u0430\u0442 \u2014 \u043D\u0435 \u043E\u0442\u043A\u0430\u0437 \u0438 \u043D\u0435 \u0443\u0441\u043F\u0435\u0445. */\n.status--warn {\n  color: var(--accent);\n  background: var(--accent-soft);\n  border-left-color: var(--accent);\n}\n\n.status--error {\n  color: var(--danger);\n  background: var(--danger-soft);\n  border-left-color: var(--danger);\n}\n\n/* \u2500\u2500 \u0422\u0430\u0431\u043B\u0438\u0446\u044B \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500 */\n\n.table-wrap {\n  overflow: auto;\n  border-radius: var(--radius);\n}\n\ntable {\n  border-collapse: separate;\n  border-spacing: 0;\n  width: 100%;\n  /* \u0421\u0443\u043C\u043C\u044B \u0438 \u043A\u043E\u043B\u0438\u0447\u0435\u0441\u0442\u0432\u0430 \u0432\u044B\u0440\u0430\u0432\u043D\u0438\u0432\u0430\u044E\u0442\u0441\u044F \u043F\u043E \u0440\u0430\u0437\u0440\u044F\u0434\u0443: \u043F\u0440\u043E\u043F\u043E\u0440\u0446\u0438\u043E\u043D\u0430\u043B\u044C\u043D\u044B\u0435 \u0446\u0438\u0444\u0440\u044B \u0432\n     \u0441\u0442\u043E\u043B\u0431\u0446\u0435 \u0447\u0438\u0441\u0435\u043B \u0447\u0438\u0442\u0430\u044E\u0442\u0441\u044F \u043A\u0430\u043A \u0447\u0438\u0441\u043B\u0430 \u0440\u0430\u0437\u043D\u043E\u0439 \u0434\u043B\u0438\u043D\u044B. */\n  font-variant-numeric: tabular-nums;\n}\n\nth {\n  position: sticky;\n  top: 0;\n  z-index: 1;\n  text-align: left;\n  font-size: 12px;\n  font-weight: 600;\n  letter-spacing: 0.02em;\n  text-transform: uppercase;\n  color: var(--text-muted);\n  background: var(--surface-sunken);\n  padding: 10px 14px;\n  border-bottom: 1px solid var(--border);\n  white-space: nowrap;\n}\n\ntd {\n  padding: 11px 14px;\n  border-bottom: 1px solid var(--border);\n  vertical-align: top;\n}\n\ntbody tr:last-child td {\n  border-bottom: 0;\n}\n\ntbody tr:hover td {\n  background: var(--hover);\n}\n\n/* \u0427\u0438\u0441\u043B\u043E\u0432\u0430\u044F \u043A\u043E\u043B\u043E\u043D\u043A\u0430: \u043F\u0440\u0430\u0432\u043E\u0435 \u0432\u044B\u0440\u0430\u0432\u043D\u0438\u0432\u0430\u043D\u0438\u0435 \u0438 \u0437\u0430\u043F\u0440\u0435\u0442 \u043F\u0435\u0440\u0435\u043D\u043E\u0441\u0430. \xAB49656.24\xBB,\n   \u0440\u0430\u0437\u043E\u0440\u0432\u0430\u043D\u043D\u043E\u0435 \u043D\u0430 \u0434\u0432\u0435 \u0441\u0442\u0440\u043E\u043A\u0438, \u0447\u0438\u0442\u0430\u0435\u0442\u0441\u044F \u043A\u0430\u043A \u0434\u0432\u0430 \u0440\u0430\u0437\u043D\u044B\u0445 \u0447\u0438\u0441\u043B\u0430. */\ntd.num,\nth.num {\n  text-align: right;\n}\n\ntd.num {\n  white-space: nowrap;\n}\n\n/* \u0422\u0430\u0431\u043B\u0438\u0446\u0430 \xAB\u043F\u043E\u0434\u043F\u0438\u0441\u044C \u2014 \u0447\u0438\u0441\u043B\u043E\xBB: \u0432\u043E \u0432\u0441\u044E \u0448\u0438\u0440\u0438\u043D\u0443 \u044D\u043A\u0440\u0430\u043D\u0430 \u0447\u0438\u0441\u043B\u043E \u0443\u0435\u0437\u0436\u0430\u0435\u0442 \u043E\u0442 \u0441\u0432\u043E\u0435\u0439\n   \u043F\u043E\u0434\u043F\u0438\u0441\u0438 \u043D\u0430 \u043F\u043E\u043B\u043C\u0435\u0442\u0440\u0430 \u043C\u043E\u043D\u0438\u0442\u043E\u0440\u0430, \u0438 \u0441\u0442\u0440\u043E\u043A\u0443 \u043F\u0440\u0438\u0445\u043E\u0434\u0438\u0442\u0441\u044F \u0447\u0438\u0442\u0430\u0442\u044C \u043B\u0438\u043D\u0435\u0439\u043A\u043E\u0439. */\n.pairs {\n  max-width: 520px;\n}\n\n.pairs td:last-child,\n.pairs th:last-child {\n  text-align: right;\n}\n\n/* \u041F\u0443\u0441\u0442\u043E\u0439 \u0441\u043F\u0438\u0441\u043E\u043A \u2014 \u044D\u0442\u043E \u0441\u043E\u0441\u0442\u043E\u044F\u043D\u0438\u0435, \u0430 \u043D\u0435 \u043E\u0442\u0441\u0443\u0442\u0441\u0442\u0432\u0438\u0435 \u043E\u0442\u0432\u0435\u0442\u0430: \u0442\u0430\u0431\u043B\u0438\u0446\u0430 \u0441 \u043E\u0434\u043D\u0438\u043C\u0438\n   \u0437\u0430\u0433\u043E\u043B\u043E\u0432\u043A\u0430\u043C\u0438 \u0432\u044B\u0433\u043B\u044F\u0434\u0438\u0442 \u043A\u0430\u043A \u043D\u0435\u0437\u0430\u0433\u0440\u0443\u0437\u0438\u0432\u0448\u0438\u0439\u0441\u044F \u044D\u043A\u0440\u0430\u043D. */\n.empty {\n  color: var(--text-muted);\n  text-align: center;\n  padding: 28px 14px;\n}\n\n/* \u2500\u2500 \u0411\u0435\u0439\u0434\u0436\u0438 \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500 */\n\n/* \u0421\u043E\u0441\u0442\u043E\u044F\u043D\u0438\u0435 \u043F\u0438\u043B\u044E\u043B\u0435\u0439: \u0432 \u043A\u043E\u043B\u043E\u043D\u043A\u0435 \u0438\u0437 \u043E\u0434\u0438\u043D\u0430\u043A\u043E\u0432\u044B\u0445 \u0441\u043B\u043E\u0432 \u0433\u043B\u0430\u0437 \u0438\u0449\u0435\u0442 \u043D\u0443\u0436\u043D\u0443\u044E \u0441\u0442\u0440\u043E\u043A\u0443\n   \u0434\u043E\u043B\u044C\u0448\u0435, \u0447\u0435\u043C \u043F\u043E \u0446\u0432\u0435\u0442\u043E\u0432\u043E\u043C\u0443 \u043F\u044F\u0442\u043D\u0443. \u0412\u0430\u0440\u0438\u0430\u043D\u0442\u044B \u043D\u0430\u0437\u0432\u0430\u043D\u044B \u043F\u043E \u0437\u043D\u0430\u0447\u0435\u043D\u0438\u044E, \u0430 \u043D\u0435 \u043F\u043E\n   \u0441\u043E\u0441\u0442\u043E\u044F\u043D\u0438\u044E \u043F\u0440\u0435\u0434\u043C\u0435\u0442\u043D\u043E\u0439 \u043E\u0431\u043B\u0430\u0441\u0442\u0438: \u043F\u0440\u0438\u043B\u043E\u0436\u0435\u043D\u0438\u0435 \u0441\u043E\u043F\u043E\u0441\u0442\u0430\u0432\u043B\u044F\u0435\u0442 \u0441\u0432\u043E\u0438 \u0441\u043E\u0441\u0442\u043E\u044F\u043D\u0438\u044F\n   \u0437\u043D\u0430\u0447\u0435\u043D\u0438\u044F\u043C, \u0438 \u043F\u0430\u043B\u0438\u0442\u0440\u0430 \u043D\u0435 \u0440\u0430\u0441\u0442\u0451\u0442 \u0432\u043C\u0435\u0441\u0442\u0435 \u0441 \u0438\u0445 \u0447\u0438\u0441\u043B\u043E\u043C. */\n.badge {\n  display: inline-block;\n  padding: 3px 10px;\n  border-radius: 999px;\n  font-size: 12.5px;\n  font-weight: 500;\n  white-space: nowrap;\n  color: var(--text-soft);\n  background: var(--hover);\n  border: 1px solid var(--border);\n}\n\n.badge--accent {\n  color: var(--accent);\n  background: var(--accent-soft);\n  border-color: var(--accent-border);\n}\n\n.badge--success {\n  color: var(--success);\n  background: var(--success-soft);\n  border-color: transparent;\n}\n\n.badge--danger {\n  color: var(--danger);\n  background: var(--danger-soft);\n  border-color: var(--danger-border);\n}\n\n/* \u041F\u043E\u043C\u0435\u0442\u043A\u0430 \u0440\u044F\u0434\u043E\u043C \u0441 \u0431\u0435\u0439\u0434\u0436\u0435\u043C \u2014 \u043D\u0435 \u0447\u0430\u0441\u0442\u044C \u0441\u043E\u0441\u0442\u043E\u044F\u043D\u0438\u044F: \u0441\u0432\u043E\u0438\u043C \u0446\u0432\u0435\u0442\u043E\u043C \u043E\u043D\u0430 \u0441\u043F\u043E\u0440\u0438\u043B\u0430 \u0431\u044B \u0441\n   \u043F\u0438\u043B\u044E\u043B\u0435\u0439, \u043F\u043E\u044D\u0442\u043E\u043C\u0443 \u0438\u0434\u0451\u0442 \u0442\u043E\u043D\u043E\u043C \u043D\u0438\u0436\u0435 \u0438 \u0440\u044F\u0434\u043E\u043C. */\n.badge-note {\n  margin-left: 6px;\n  color: var(--text-muted);\n  font-size: 12.5px;\n}\n\n/* \u2500\u2500 \u041F\u043E\u043B\u044F \u0444\u043E\u0440\u043C\u044B \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500 */\n\n/* \u0420\u0430\u0437\u0434\u0435\u043B \u0433\u0440\u0443\u043F\u043F\u0438\u0440\u0443\u0435\u0442 \u043F\u043E\u043B\u044F \u043F\u043E \u0441\u043C\u044B\u0441\u043B\u0443: \u043F\u044F\u0442\u043D\u0430\u0434\u0446\u0430\u0442\u044C \u043F\u043E\u043B\u0435\u0439 \u043F\u043E\u0434\u0440\u044F\u0434 \u0431\u0435\u0437 \u0434\u0435\u043B\u0435\u043D\u0438\u044F\n   \u0447\u0438\u0442\u0430\u044E\u0442\u0441\u044F \u043A\u0430\u043A \u0430\u043D\u043A\u0435\u0442\u0430, \u0432 \u043A\u043E\u0442\u043E\u0440\u043E\u0439 \u043A\u0430\u0436\u0434\u044B\u0439 \u0440\u0430\u0437 \u0438\u0449\u0435\u0448\u044C \u043D\u0443\u0436\u043D\u0443\u044E \u0441\u0442\u0440\u043E\u043A\u0443 \u0437\u0430\u043D\u043E\u0432\u043E. */\n.section__title {\n  margin: 0 0 8px;\n  font-size: 12px;\n  font-weight: 600;\n  letter-spacing: 0.04em;\n  text-transform: uppercase;\n  color: var(--text-muted);\n}\n\n.fields-grid {\n  display: grid;\n  grid-template-columns: repeat(2, minmax(0, 1fr));\n  gap: 10px 12px;\n}\n\n.field {\n  display: block;\n  margin: 0;\n  min-width: 0;\n}\n\n/* \u041F\u043E\u043B\u0435 \u0432\u043E \u0432\u0441\u044E \u0448\u0438\u0440\u0438\u043D\u0443 \u0441\u0435\u0442\u043A\u0438: \u0430\u0434\u0440\u0435\u0441 \u0438\u043B\u0438 \u043D\u0430\u0438\u043C\u0435\u043D\u043E\u0432\u0430\u043D\u0438\u0435 \u0432 \u0434\u0432\u0435 \u043A\u043E\u043B\u043E\u043D\u043A\u0438 \u043D\u0435 \u043F\u043E\u043C\u0435\u0449\u0430\u0435\u0442\u0441\u044F\n   \u0438 \u043F\u0435\u0440\u0435\u043D\u043E\u0441\u0438\u0442\u0441\u044F \u0442\u0430\u043C, \u0433\u0434\u0435 \u043F\u0435\u0440\u0435\u043D\u043E\u0441\u0438\u0442\u044C \u043D\u0435\u0447\u0435\u0433\u043E. */\n.field--wide {\n  grid-column: 1 / -1;\n}\n\n.field__label {\n  display: block;\n  margin-bottom: 4px;\n  font-size: 12.5px;\n  color: var(--text-soft);\n}\n\ninput,\nselect,\ntextarea {\n  display: block;\n  width: 100%;\n  padding: 8px 10px;\n  font: inherit;\n  color: var(--text);\n  background: var(--surface);\n  border: 1px solid var(--border-strong);\n  border-radius: var(--radius-sm);\n  font-variant-numeric: tabular-nums;\n}\n\ninput:focus,\nselect:focus,\ntextarea:focus {\n  border-color: var(--accent);\n}\n\n/* \u041E\u0434\u0438\u043D\u043E\u0447\u043D\u043E\u0435 \u043F\u043E\u043B\u0435 \u043D\u0435 \u0440\u0430\u0441\u0442\u044F\u0433\u0438\u0432\u0430\u0435\u0442\u0441\u044F \u0432\u043E \u0432\u0441\u044E \u0448\u0438\u0440\u0438\u043D\u0443 \u044D\u043A\u0440\u0430\u043D\u0430: \u0441\u0442\u0440\u043E\u043A\u0430 \u0432\u0432\u043E\u0434\u0430 \u0432 \u0442\u044B\u0441\u044F\u0447\u0443\n   \u043F\u0438\u043A\u0441\u0435\u043B\u0435\u0439 \u0447\u0438\u0442\u0430\u0435\u0442\u0441\u044F \u043A\u0430\u043A \u043F\u0440\u043E\u043C\u0430\u0445 \u0440\u0430\u0441\u043A\u043B\u0430\u0434\u043A\u0438, \u0430 \u043D\u0435 \u043A\u0430\u043A \u043F\u0440\u0438\u0433\u043B\u0430\u0448\u0435\u043D\u0438\u0435 \u043F\u0438\u0441\u0430\u0442\u044C \u0434\u043B\u0438\u043D\u043D\u043E.\n   \u0412 \u0441\u0435\u0442\u043A\u0435 \u0448\u0438\u0440\u0438\u043D\u0443 \u0437\u0430\u0434\u0430\u0451\u0442 \u043A\u043E\u043B\u043E\u043D\u043A\u0430, \u043F\u043E\u044D\u0442\u043E\u043C\u0443 \u0442\u0430\u043C \u043E\u0433\u0440\u0430\u043D\u0438\u0447\u0435\u043D\u0438\u0435 \u0441\u043D\u0438\u043C\u0430\u0435\u0442\u0441\u044F. */\ninput,\nselect,\ntextarea {\n  max-width: 32rem;\n}\n\n.field input,\n.field select,\n.field textarea {\n  max-width: none;\n}\n\nfieldset {\n  border: 0;\n  padding: 0;\n  margin: 0;\n  min-width: 0;\n  display: flex;\n  flex-direction: column;\n  gap: 14px;\n}\n\n/* \u041D\u0435\u0437\u0430\u043F\u043E\u043B\u043D\u0435\u043D\u043D\u043E\u0435 \u043F\u043E\u043B\u0435 \u0432\u0438\u0434\u043D\u043E \u0434\u043E \u0432\u0441\u044F\u043A\u043E\u0439 \u043F\u0440\u043E\u0432\u0435\u0440\u043A\u0438: \u0438\u0441\u043A\u0430\u0442\u044C \u0435\u0433\u043E \u043F\u0435\u0440\u0435\u0447\u0438\u0442\u044B\u0432\u0430\u043D\u0438\u0435\u043C \u0444\u043E\u0440\u043C\u044B\n   \u2014 \u0441\u0430\u043C\u0430\u044F \u0434\u043E\u043B\u0433\u0430\u044F \u0447\u0430\u0441\u0442\u044C \u0440\u0430\u0431\u043E\u0442\u044B. \u041F\u043E\u0434\u0441\u0432\u0435\u0442\u043A\u0430 \u0441\u043D\u0438\u043C\u0430\u0435\u0442\u0441\u044F \u0441\u0430\u043C\u0430, \u043A\u0430\u043A \u0442\u043E\u043B\u044C\u043A\u043E \u0432 \u043F\u043E\u043B\u0435\n   \u043F\u043E\u044F\u0432\u043B\u044F\u0435\u0442\u0441\u044F \u0437\u043D\u0430\u0447\u0435\u043D\u0438\u0435. */\n.is-empty {\n  background: var(--accent-soft);\n  border-color: var(--accent-border);\n}\n\n/* \u041E\u0442\u043A\u0430\u0437 \u043F\u0440\u0438\u0451\u043C\u043D\u0438\u043A\u0430 \u043F\u043E\u0432\u0435\u0440\u0445 \u043F\u043E\u0434\u0441\u0432\u0435\u0442\u043A\u0438: \u043A\u0440\u0430\u0441\u043D\u044B\u0439 \u0433\u043E\u0432\u043E\u0440\u0438\u0442 \xAB\u044D\u0442\u043E \u0443\u0436\u0435 \u043E\u0442\u043F\u0440\u0430\u0432\u043B\u044F\u043B\u0438 \u0438 \u043D\u0435\n   \u043F\u0440\u0438\u043D\u044F\u043B\u0438\xBB, \u0440\u044B\u0436\u0438\u0439 \u2014 \xAB\u0437\u0434\u0435\u0441\u044C \u043F\u0443\u0441\u0442\u043E\xBB. */\n.invalid {\n  border-color: var(--danger);\n  background: var(--danger-soft);\n}\n\n/* \u2500\u2500 \u041A\u0440\u0443\u0442\u0438\u043B\u043A\u0430 \u0434\u043B\u0438\u0442\u0435\u043B\u044C\u043D\u043E\u0433\u043E \u0434\u0435\u0439\u0441\u0442\u0432\u0438\u044F \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500 */\n\n/* \u041F\u043E\u043A\u0430\u0437\u044B\u0432\u0430\u0435\u0442\u0441\u044F \u043A\u043B\u0430\u0441\u0441\u043E\u043C is-busy \u043D\u0430 \u0441\u0430\u043C\u043E\u043C \u0434\u0435\u0439\u0441\u0442\u0432\u0438\u0438: \u043E\u0442\u0434\u0435\u043B\u044C\u043D\u0430\u044F \u0441\u0442\u0440\u043E\u043A\u0430 \u0441\u043E\u0441\u0442\u043E\u044F\u043D\u0438\u044F\n   \u0443\u0432\u043E\u0434\u0438\u0442 \u0432\u0437\u0433\u043B\u044F\u0434 \u0441 \u0442\u043E\u0433\u043E \u043C\u0435\u0441\u0442\u0430, \u043A\u0443\u0434\u0430 \u0447\u0435\u043B\u043E\u0432\u0435\u043A \u0442\u043E\u043B\u044C\u043A\u043E \u0447\u0442\u043E \u043D\u0430\u0436\u0430\u043B. \u041A\u043D\u043E\u043F\u043A\u0430 \u043D\u0430 \u044D\u0442\u043E\n   \u0432\u0440\u0435\u043C\u044F \u0432\u044B\u043A\u043B\u044E\u0447\u0435\u043D\u0430, \u043D\u043E \u043F\u0440\u0438\u0433\u043B\u0443\u0448\u0435\u043D\u0430 \u043C\u0435\u043D\u044C\u0448\u0435 \u043E\u0431\u044B\u0447\u043D\u043E\u0433\u043E disabled \u2014 \u0438\u043D\u0430\u0447\u0435 \u0430\u043D\u0438\u043C\u0430\u0446\u0438\u044F\n   \u0447\u0438\u0442\u0430\u0435\u0442\u0441\u044F \u043A\u0430\u043A \u043F\u043E\u0434\u0432\u0438\u0441\u0448\u0430\u044F. */\n.spinner {\n  display: none;\n  width: 14px;\n  height: 14px;\n  border: 2px solid currentColor;\n  border-right-color: transparent;\n  border-radius: 50%;\n  opacity: 0.75;\n  animation: spin 0.7s linear infinite;\n}\n\n.is-busy .spinner {\n  display: inline-block;\n}\n\nbutton.is-busy:disabled {\n  opacity: 0.8;\n  cursor: progress;\n}\n\n@keyframes spin {\n  to {\n    transform: rotate(360deg);\n  }\n}\n\n/* \u0423\u0432\u0430\u0436\u0435\u043D\u0438\u0435 \u043A \u043D\u0430\u0441\u0442\u0440\u043E\u0439\u043A\u0435 \xAB\u043C\u0435\u043D\u044C\u0448\u0435 \u0434\u0432\u0438\u0436\u0435\u043D\u0438\u044F\xBB: \u0432\u0440\u0430\u0449\u0435\u043D\u0438\u0435 \u043E\u0441\u0442\u0430\u0451\u0442\u0441\u044F \u043F\u0440\u0438\u0437\u043D\u0430\u043A\u043E\u043C \u0440\u0430\u0431\u043E\u0442\u044B,\n   \u043D\u043E \u043F\u0435\u0440\u0435\u0441\u0442\u0430\u0451\u0442 \u043C\u0435\u043B\u044C\u0442\u0435\u0448\u0438\u0442\u044C. */\n@media (prefers-reduced-motion: reduce) {\n  .spinner {\n    animation-duration: 2.4s;\n  }\n}\n\n/* \u2500\u2500 \u0420\u0430\u0441\u043A\u043B\u0430\u0434\u043A\u0438 \u043C\u0430\u043A\u0435\u0442\u043E\u0432 \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500 */\n\n/* \u041C\u0435\u043D\u044E \u0441\u043B\u0435\u0432\u0430 (navPosition: "side"): \u0448\u0430\u043F\u043A\u0430 \u0432\u043E \u0432\u0441\u044E \u0448\u0438\u0440\u0438\u043D\u0443, \u043F\u043E\u0434 \u043D\u0435\u0439 \u043C\u0435\u043D\u044E \u0438\n   \u0441\u043E\u0434\u0435\u0440\u0436\u0438\u043C\u043E\u0435. \u0420\u0430\u0437\u0434\u0435\u043B\u043E\u0432 \u0431\u043E\u043B\u044C\u0448\u0435, \u0447\u0435\u043C \u043F\u043E\u043C\u0435\u0449\u0430\u0435\u0442\u0441\u044F \u0432 \u0441\u0442\u0440\u043E\u043A\u0443 \u0448\u0430\u043F\u043A\u0438. */\n.app-shell--side {\n  display: grid;\n  grid-template-columns: 220px minmax(0, 1fr);\n  grid-template-rows: auto 1fr;\n  min-height: 100vh;\n}\n\n.app-shell--side > .app-bar {\n  grid-column: 1 / -1;\n}\n\n.app-shell--side > main {\n  width: 100%;\n}\n\n.side-nav {\n  display: flex;\n  flex-direction: column;\n  gap: 2px;\n  padding: 16px 10px;\n  background: var(--panel);\n  border-right: 1px solid var(--border);\n}\n\n.side-nav a {\n  display: block;\n  padding: 7px 12px;\n  border-radius: var(--radius-sm);\n  color: var(--text-soft);\n  text-decoration: none;\n}\n\n.side-nav a:hover {\n  color: var(--text);\n  background: var(--hover);\n}\n\n.side-nav a[aria-current="page"] {\n  color: var(--text);\n  background: var(--hover);\n  font-weight: 600;\n}\n\n/* \u041F\u043B\u0438\u0442\u043A\u0438 \u0446\u0438\u0444\u0440 \u0434\u0430\u0448\u0431\u043E\u0440\u0434\u0430: \u0441\u043A\u043E\u043B\u044C\u043A\u043E \u0432\u043B\u0435\u0437\u0435\u0442 \u0432 \u0441\u0442\u0440\u043E\u043A\u0443, \u043D\u0435 \u0443\u0436\u0435 160px. */\n.kpis {\n  display: grid;\n  grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));\n  gap: 12px;\n}\n\n.kpi {\n  display: flex;\n  flex-direction: column;\n  gap: 4px;\n  padding: 14px 16px;\n  background: var(--surface);\n  border: 1px solid var(--border);\n  border-radius: var(--radius);\n}\n\n.kpi__label {\n  font-size: 12.5px;\n  color: var(--text-soft);\n}\n\n.kpi__value {\n  font-size: 22px;\n  font-weight: 600;\n  font-variant-numeric: tabular-nums;\n  letter-spacing: -0.01em;\n}\n\n/* \xAB\u0421\u043F\u0438\u0441\u043E\u043A + \u043A\u0430\u0440\u0442\u043E\u0447\u043A\u0430\xBB: \u0441\u043F\u0438\u0441\u043E\u043A \u0443\u0436\u0435 \u043A\u0430\u0440\u0442\u043E\u0447\u043A\u0438, \u043D\u0430 \u0443\u0437\u043A\u043E\u043C \u2014 \u043E\u0434\u043D\u0430 \u043A\u043E\u043B\u043E\u043D\u043A\u0430. */\n.split {\n  display: grid;\n  grid-template-columns: minmax(220px, 1fr) 2fr;\n  gap: 16px;\n  align-items: start;\n}\n\n/* \u0412\u044B\u0431\u0438\u0440\u0430\u0435\u043C\u044B\u0439 \u0441\u043F\u0438\u0441\u043E\u043A: \u0432\u044B\u0431\u0440\u0430\u043D\u043D\u0430\u044F \u0441\u0442\u0440\u043E\u043A\u0430 \u043F\u043E\u043C\u0435\u0447\u0430\u0435\u0442\u0441\u044F aria-current="true". */\n.list-select {\n  display: flex;\n  flex-direction: column;\n  gap: 2px;\n  margin: 0;\n  padding: 6px;\n  list-style: none;\n  background: var(--surface);\n  border: 1px solid var(--border);\n  border-radius: var(--radius);\n}\n\n.list-select__item {\n  display: block;\n  padding: 8px 10px;\n  border-radius: var(--radius-sm);\n  color: var(--text);\n  text-decoration: none;\n}\n\n.list-select__item:hover {\n  background: var(--hover);\n}\n\n.list-select__item[aria-current="true"] {\n  background: var(--accent-soft);\n  box-shadow: inset 3px 0 0 var(--accent);\n  font-weight: 600;\n}\n\n/* \u0428\u0430\u0433\u0438 \u043C\u0430\u0441\u0442\u0435\u0440\u0430: \u043F\u0440\u043E\u0439\u0434\u0435\u043D\u043D\u044B\u0435, \u0442\u0435\u043A\u0443\u0449\u0438\u0439 \u0438 \u043E\u0441\u0442\u0430\u0432\u0448\u0438\u0435\u0441\u044F \u0440\u0430\u0437\u043B\u0438\u0447\u0430\u044E\u0442\u0441\u044F \u043A\u0440\u0443\u0436\u043A\u043E\u043C. */\n.steps {\n  display: flex;\n  flex-wrap: wrap;\n  gap: 8px 20px;\n  margin: 0;\n  padding: 0;\n  list-style: none;\n  counter-reset: step;\n}\n\n.step {\n  display: inline-flex;\n  align-items: center;\n  gap: 8px;\n  color: var(--text-muted);\n  counter-increment: step;\n}\n\n.step::before {\n  content: counter(step);\n  display: inline-grid;\n  place-items: center;\n  width: 24px;\n  height: 24px;\n  border-radius: 50%;\n  font-size: 12px;\n  font-weight: 600;\n  border: 1px solid var(--border-strong);\n  background: var(--surface);\n}\n\n.step--done {\n  color: var(--text-soft);\n}\n\n.step--done::before {\n  content: "\u2713";\n  color: var(--accent);\n  border-color: var(--accent-border);\n  background: var(--accent-soft);\n}\n\n.step--current {\n  color: var(--text);\n  font-weight: 600;\n}\n\n.step--current::before {\n  color: var(--accent-contrast);\n  background: var(--accent);\n  border-color: var(--accent);\n}\n\n@media (max-width: 720px) {\n  .app-shell--side {\n    grid-template-columns: minmax(0, 1fr);\n    grid-template-rows: auto auto 1fr;\n  }\n\n  /* \u041C\u0435\u043D\u044E \u0441\u0442\u0430\u043D\u043E\u0432\u0438\u0442\u0441\u044F \u0433\u043E\u0440\u0438\u0437\u043E\u043D\u0442\u0430\u043B\u044C\u043D\u043E\u0439 \u043F\u043E\u043B\u043E\u0441\u043E\u0439 \u043F\u043E\u0434 \u0448\u0430\u043F\u043A\u043E\u0439. */\n  .side-nav {\n    flex-direction: row;\n    overflow-x: auto;\n    padding: 8px 16px;\n    border-right: 0;\n    border-bottom: 1px solid var(--border);\n  }\n\n  .side-nav a {\n    white-space: nowrap;\n  }\n\n  .split {\n    grid-template-columns: minmax(0, 1fr);\n  }\n}\n\n/* \u2500\u2500 \u0423\u0437\u043A\u043E\u0435 \u043E\u043A\u043D\u043E \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500 */\n\n@media (max-width: 700px) {\n  main,\n  .page {\n    padding: 16px;\n  }\n\n  .app-bar {\n    padding: 12px 16px;\n  }\n\n  .fields-grid {\n    grid-template-columns: 1fr;\n  }\n}\n';

// ../../usr/local/lib/node_modules/@iskra/apps/dist/ui.js
var APP_STYLESHEET_PATH = "iskra.css";
var APP_STYLESHEET_CONTENT_TYPE = "text/css; charset=utf-8";
var APP_CSP = "default-src 'self'; object-src 'none'; frame-ancestors 'none'";
var stylesheetETag = `"${createHash("sha256").update(appStylesheet).digest("base64url")}"`;
function appStylesheetResponse(request) {
  const headers = {
    "content-type": APP_STYLESHEET_CONTENT_TYPE,
    "cache-control": "no-cache",
    etag: stylesheetETag
  };
  if (request?.headers.get("if-none-match") === stylesheetETag) {
    return new Response(null, { status: 304, headers });
  }
  return new Response(appStylesheet, { status: 200, headers });
}
var APP_TITLE_HEADER = "x-iskra-app-title";
function appTitle(request, fallback) {
  const raw2 = request.headers.get(APP_TITLE_HEADER);
  if (!raw2)
    return fallback;
  try {
    const title = decodeURIComponent(raw2).trim();
    return title || fallback;
  } catch {
    return fallback;
  }
}
var APP_HOME_URL_HEADER = "x-iskra-home-url";
var APP_VIEWER_NAME_HEADER = "x-iskra-viewer-name";
function appHomeURL(request) {
  const raw2 = request.headers.get(APP_HOME_URL_HEADER)?.trim();
  if (!raw2)
    return null;
  try {
    const url = new URL(raw2);
    if (url.protocol !== "https:" && url.protocol !== "http:" || url.username || url.password)
      return null;
    return raw2;
  } catch {
    return null;
  }
}
function appViewerName(request) {
  const raw2 = request.headers.get(APP_VIEWER_NAME_HEADER);
  if (!raw2)
    return null;
  try {
    return decodeURIComponent(raw2).trim() || null;
  } catch {
    return null;
  }
}
function initials(name) {
  return name.split(/\s+/).filter(Boolean).slice(0, 2).map((word) => [...word][0].toUpperCase()).join("");
}
var BRAND_LOGO = '<svg class="app-bar__logo" viewBox="0 0 24 24" width="20" height="20" aria-hidden="true"><rect class="app-bar__logo-bg" width="24" height="24" rx="6"/><path class="app-bar__logo-spark" d="M12 5l1.7 4.9 4.9 1.7-4.9 1.7L12 18.2l-1.7-4.9-4.9-1.7 4.9-1.7z"/></svg>';
var BRAND_TEXT = `${BRAND_LOGO}<b>Iskra</b> Apps`;
var PAGE_STRINGS = {
  ru: { home: "\u0412\u0441\u0435 \u043F\u0440\u0438\u043B\u043E\u0436\u0435\u043D\u0438\u044F \u0432 \u0418\u0441\u043A\u0440\u0435", sections: "\u0420\u0430\u0437\u0434\u0435\u043B\u044B" },
  en: { home: "All apps in Iskra", sections: "Sections" }
};
function pageStrings(lang) {
  return lang.trim().toLowerCase().split("-")[0] === "en" ? PAGE_STRINGS.en : PAGE_STRINGS.ru;
}
function appPage(options) {
  const style = options.style ?? "iskra";
  if (!isAppStyle(style)) {
    throw new Error(`\u043D\u0435\u0438\u0437\u0432\u0435\u0441\u0442\u043D\u044B\u0439 \u0441\u0442\u0438\u043B\u044C \u043E\u0444\u043E\u0440\u043C\u043B\u0435\u043D\u0438\u044F ${JSON.stringify(style)}; \u0434\u043E\u043F\u0443\u0441\u0442\u0438\u043C\u044B: ${APP_STYLES.join(", ")}`);
  }
  const styleAttr = style === "iskra" ? "" : ` data-style="${style}"`;
  const lang = options.lang ?? "ru";
  const strings = pageStrings(lang);
  const links = (options.nav ?? []).map((link) => `<a href="${escapeHTML(link.href)}"${link.current ? ' aria-current="page"' : ""}>${escapeHTML(link.label)}</a>`).join("");
  const side = options.navPosition === "side" && links !== "";
  const title = escapeHTML(options.title);
  const homeURL = options.request ? appHomeURL(options.request) : null;
  const viewer = options.request ? appViewerName(options.request) : null;
  const brand = homeURL ? `<a class="app-bar__brand" href="${escapeHTML(homeURL)}" title="${escapeHTML(strings.home)}">${BRAND_TEXT}</a>` : `<span class="app-bar__brand">${BRAND_TEXT}</span>`;
  const viewerBlock = viewer ? `<span class="app-bar__viewer" title="${escapeHTML(viewer)}"><span class="app-bar__avatar" aria-hidden="true">${escapeHTML(initials(viewer))}</span><span class="app-bar__viewer-name">${escapeHTML(viewer)}</span></span>` : "";
  const topNav = links && !side ? `<nav class="nav">${links}</nav>` : "";
  const sideNav = side ? `<nav class="side-nav" aria-label="${escapeHTML(strings.sections)}">${links}</nav>
` : "";
  return `<!doctype html>
<html lang="${escapeHTML(lang)}"${styleAttr}>
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>${title}</title>
<link rel="stylesheet" href="${APP_STYLESHEET_PATH}" />
${options.head ?? ""}
</head>
<body${side ? ' class="app-shell--side"' : ""}>
<header class="app-bar">
${brand}
<span class="app-bar__sep" aria-hidden="true">/</span>
<h1 class="app-bar__title">${title}</h1>
<span class="app-bar__spacer"></span>
${topNav}
${viewerBlock}
</header>
${sideNav}<main class="page${options.wide ? " page--wide" : ""}">
${options.body}
</main>
</body>
</html>
`;
}
function escapeHTML(value) {
  return value.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;").replace(/'/g, "&#39;");
}

// ../../usr/local/lib/node_modules/@iskra/apps/dist/app-api.js
import { readFileSync } from "node:fs";
import { resolve } from "node:path";

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/hono/dist/http-exception.js
var HTTPException = class extends Error {
  res;
  status;
  /**
  * Creates an instance of `HTTPException`.
  * @param status - HTTP status code for the exception. Defaults to 500.
  * @param options - Additional options for the exception.
  */
  constructor(status = 500, options) {
    super(options?.message, { cause: options?.cause });
    this.res = options?.res;
    this.status = status;
  }
  /**
  * Returns the response object associated with the exception.
  * If a response object is not provided, a new response is created with the error message and status code.
  * @returns The response object.
  */
  getResponse() {
    if (this.res) return new Response(this.res.body, {
      status: this.status,
      headers: this.res.headers
    });
    return new Response(this.message, { status: this.status });
  }
};

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/hono/dist/request/constants.js
var GET_MATCH_RESULT = /* @__PURE__ */ Symbol();

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/hono/dist/utils/buffer.js
var bufferToFormData = (arrayBuffer, contentType2) => {
  return new Response(arrayBuffer, { headers: { "Content-Type": contentType2.replace(/^[^;]+/, (mediaType) => mediaType.toLowerCase()) } }).formData();
};

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/hono/dist/utils/body.js
var MAX_NESTED_OBJECTS = 1e4;
var isRawRequest = (request) => "headers" in request;
var parseBody = async (request, options = /* @__PURE__ */ Object.create(null)) => {
  const { all = false, dot = false } = options;
  const mediaType = (isRawRequest(request) ? request.headers : request.raw.headers).get("Content-Type")?.split(";")[0].trim().toLowerCase();
  if (mediaType === "multipart/form-data" || mediaType === "application/x-www-form-urlencoded") return parseFormData(request, {
    all,
    dot
  });
  return {};
};
async function parseFormData(request, options) {
  if (!isRawRequest(request) && request.bodyCache.formData) return convertFormDataToBodyData(await request.bodyCache.formData, options);
  const headers = isRawRequest(request) ? request.headers : request.raw.headers;
  const arrayBuffer = await request.arrayBuffer();
  const formDataPromise = bufferToFormData(arrayBuffer, headers.get("Content-Type") || "");
  if (!isRawRequest(request)) request.bodyCache.formData = formDataPromise;
  const formData = await formDataPromise;
  if (formData) return convertFormDataToBodyData(formData, options);
  return {};
}
function convertFormDataToBodyData(formData, options) {
  const form = /* @__PURE__ */ Object.create(null);
  const nestingState = { count: 0 };
  formData.forEach((value, key) => {
    if (!(options.all || key.endsWith("[]"))) form[key] = value;
    else handleParsingAllValues(form, key, value);
  });
  if (options.dot) Object.entries(form).forEach(([key, value]) => {
    if (key.includes(".")) {
      handleParsingNestedValues(form, key, value, nestingState);
      delete form[key];
    }
  });
  return form;
}
var handleParsingAllValues = (form, key, value) => {
  if (form[key] !== void 0) {
    if (Array.isArray(form[key])) form[key].push(value);
    else form[key] = [form[key], value];
  } else if (!key.endsWith("[]")) form[key] = value;
  else form[key] = [value];
};
var handleParsingNestedValues = (form, key, value, state2) => {
  if (/(?:^|\.)__proto__\./.test(key)) return;
  let nestedForm = form;
  const keys = key.split(".", 34);
  if (keys.length > 33) throwNestingLimitExceeded();
  keys.forEach((key2, index) => {
    if (index === keys.length - 1) nestedForm[key2] = value;
    else {
      if (!nestedForm[key2] || typeof nestedForm[key2] !== "object" || Array.isArray(nestedForm[key2]) || nestedForm[key2] instanceof File) {
        if (state2.count++ >= MAX_NESTED_OBJECTS) throwNestingLimitExceeded();
        nestedForm[key2] = /* @__PURE__ */ Object.create(null);
      }
      nestedForm = nestedForm[key2];
    }
  });
};
var throwNestingLimitExceeded = () => {
  throw new Error("Nesting limit exceeded");
};

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/hono/dist/utils/url.js
var splitPath = (path) => {
  const paths = path.split("/");
  if (paths[0] === "") paths.shift();
  return paths;
};
var splitRoutingPath = (routePath2) => {
  const { groups, path } = extractGroupsFromPath(routePath2);
  const paths = splitPath(path);
  return replaceGroupMarks(paths, groups);
};
var extractGroupsFromPath = (path) => {
  const groups = [];
  path = path.replace(/\{[^}]+\}/g, (match2, index) => {
    const mark = `@${index}`;
    groups.push([mark, match2]);
    return mark;
  });
  return {
    groups,
    path
  };
};
var replaceGroupMarks = (paths, groups) => {
  for (let i = groups.length - 1; i >= 0; i--) {
    const [mark] = groups[i];
    for (let j = paths.length - 1; j >= 0; j--) if (paths[j].includes(mark)) {
      paths[j] = paths[j].replace(mark, groups[i][1]);
      break;
    }
  }
  return paths;
};
var patternCache = {};
var getPattern = (label, next) => {
  if (label === "*") return "*";
  const match2 = label.match(/^\:([^\{\}]+)(?:\{(.+)\})?$/);
  if (match2) {
    const cacheKey3 = `${label}#${next}`;
    if (!patternCache[cacheKey3]) {
      if (match2[2]) patternCache[cacheKey3] = next && next[0] !== ":" && next[0] !== "*" ? [
        cacheKey3,
        match2[1],
        new RegExp(`^${match2[2]}(?=/${next})`)
      ] : [
        label,
        match2[1],
        new RegExp(`^${match2[2]}$`)
      ];
      else patternCache[cacheKey3] = [
        label,
        match2[1],
        true
      ];
    }
    return patternCache[cacheKey3];
  }
  return null;
};
var tryDecode = (str, decoder) => {
  try {
    return decoder(str);
  } catch {
    return str.replace(/(?:%[0-9A-Fa-f]{2})+/g, (match2) => {
      try {
        return decoder(match2);
      } catch {
        return match2;
      }
    });
  }
};
var decodeURIWithPreservedPercent = (value) => decodeURI(value.includes("%25") ? value.replace(/%25/g, "%2525") : value);
var getPath = (request) => {
  const url = request.url;
  const start = url.indexOf("/", url.indexOf(":") + 4);
  let i = start;
  for (; i < url.length; i++) {
    const charCode = url.charCodeAt(i);
    if (charCode === 37) {
      const queryIndex = url.indexOf("?", i);
      const hashIndex = url.indexOf("#", i);
      const end = queryIndex === -1 ? hashIndex === -1 ? void 0 : hashIndex : hashIndex === -1 ? queryIndex : Math.min(queryIndex, hashIndex);
      const path = url.slice(start, end);
      const decoded = tryDecode(path, decodeURIWithPreservedPercent);
      if (/%(?![0-9A-Fa-f]{2})/.test(path)) {
        const rewritten = new URL("http://localhost");
        rewritten.pathname = decoded.replace(/[\\\t\n\r]/g, encodeURIComponent);
        if (tryDecode(rewritten.pathname, decodeURIWithPreservedPercent) !== decoded) return tryDecode(path.replace(/%(?![0-9A-Fa-f]{2})/g, "%25"), decodeURIWithPreservedPercent);
      }
      return decoded;
    } else if (charCode === 63 || charCode === 35) break;
  }
  return url.slice(start, i);
};
var getPathNoStrict = (request) => {
  const result = getPath(request);
  return result.length > 1 && result.at(-1) === "/" ? result.slice(0, -1) : result;
};
var mergePath = (base, sub, ...rest) => {
  if (rest.length) sub = mergePath(sub, ...rest);
  return `${base?.[0] === "/" ? "" : "/"}${base}${sub === "/" ? "" : `${base?.at(-1) === "/" ? "" : "/"}${sub?.[0] === "/" ? sub.slice(1) : sub}`}`;
};
var checkOptionalParameter = (path) => {
  if (path.charCodeAt(path.length - 1) !== 63 || !path.includes(":")) return null;
  const segments = path.split("/");
  const results = [];
  let basePath = "";
  segments.forEach((segment) => {
    if (segment !== "" && !/\:/.test(segment)) basePath += "/" + segment;
    else if (/\:/.test(segment)) {
      if (segment.charCodeAt(segment.length - 1) === 63) {
        if (results.length === 0 && basePath === "") results.push("/");
        else results.push(basePath);
        const optionalSegment = segment.slice(0, -1);
        basePath += "/" + optionalSegment;
        results.push(basePath);
      } else basePath += "/" + segment;
    }
  });
  return results.filter((v, i, a) => a.indexOf(v) === i);
};
var tryDecodeURIComponent = (str) => str.indexOf("%") !== -1 ? tryDecode(str, decodeURIComponent_) : str;
var _decodeURI = (value) => {
  if (value.indexOf("+") !== -1) value = value.replace(/\+/g, " ");
  return tryDecodeURIComponent(value);
};
var _getQueryParam = (url, key, multiple) => {
  const hashIndex = url.indexOf("#", 8);
  if (hashIndex !== -1) url = url.slice(0, hashIndex);
  let encoded;
  if (!multiple && key && !/[%+&=]/.test(key)) {
    const queryIndex = url.indexOf("?", 8);
    let keyIndex2 = queryIndex;
    if (keyIndex2 === -1) return;
    if (!url.startsWith(key, keyIndex2 + 1)) keyIndex2 = url.indexOf(`&${key}`, keyIndex2 + 1);
    while (keyIndex2 !== -1) {
      const trailingKeyCode = url.charCodeAt(keyIndex2 + key.length + 1);
      if (trailingKeyCode === 61 || trailingKeyCode === 38 || isNaN(trailingKeyCode)) {
        if (keyIndex2 > queryIndex && /(?:^|&)[^=&]*[%+]/.test(url.slice(queryIndex + 1, keyIndex2))) break;
        if (trailingKeyCode === 61) {
          const valueIndex = keyIndex2 + key.length + 2;
          const endIndex = url.indexOf("&", valueIndex);
          return _decodeURI(url.slice(valueIndex, endIndex === -1 ? void 0 : endIndex));
        }
        return "";
      }
      keyIndex2 = url.indexOf(`&${key}`, keyIndex2 + 1);
    }
    encoded = /[%+]/.test(url);
    if (!encoded) return;
  }
  const results = /* @__PURE__ */ Object.create(null);
  encoded ??= /[%+]/.test(url);
  let keyIndex = url.indexOf("?", 8);
  while (keyIndex !== -1) {
    const nextKeyIndex = url.indexOf("&", keyIndex + 1);
    let valueIndex = url.indexOf("=", keyIndex);
    if (valueIndex > nextKeyIndex && nextKeyIndex !== -1) valueIndex = -1;
    let name = url.slice(keyIndex + 1, valueIndex === -1 ? nextKeyIndex === -1 ? void 0 : nextKeyIndex : valueIndex);
    if (encoded) name = _decodeURI(name);
    keyIndex = nextKeyIndex;
    if (name === "") continue;
    let value;
    if (valueIndex === -1) value = "";
    else {
      value = url.slice(valueIndex + 1, nextKeyIndex === -1 ? void 0 : nextKeyIndex);
      if (encoded) value = _decodeURI(value);
    }
    if (multiple) {
      if (!(results[name] && Array.isArray(results[name]))) results[name] = [];
      results[name].push(value);
    } else results[name] ??= value;
  }
  return key ? results[key] : results;
};
var getQueryParam = _getQueryParam;
var getQueryParams = (url, key) => {
  return _getQueryParam(url, key, true);
};
var decodeURIComponent_ = decodeURIComponent;

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/hono/dist/request.js
var HonoRequest = class {
  /**
  * `.raw` can get the raw Request object.
  *
  * @see {@link https://hono.dev/docs/api/request#raw}
  *
  * @example
  * ```ts
  * // For Cloudflare Workers
  * app.post('/', async (c) => {
  *   const metadata = c.req.raw.cf?.hostMetadata?
  *   ...
  * })
  * ```
  */
  raw;
  #validatedData;
  #matchResult;
  routeIndex = 0;
  /**
  * `.path` can get the pathname of the request.
  *
  * @see {@link https://hono.dev/docs/api/request#path}
  *
  * @example
  * ```ts
  * app.get('/about/me', (c) => {
  *   const pathname = c.req.path // `/about/me`
  * })
  * ```
  */
  path;
  bodyCache = {};
  constructor(request, path = "/", matchResult = [[]]) {
    this.raw = request;
    this.path = path;
    this.#matchResult = matchResult;
  }
  param(key) {
    return key ? this.#getDecodedParam(key) : this.#getAllDecodedParams();
  }
  #getDecodedParam(key) {
    const paramKey = this.#matchResult[0][this.routeIndex]?.[1][key];
    const param = this.#getParamValue(paramKey);
    return param && tryDecodeURIComponent(param);
  }
  #getAllDecodedParams() {
    const decoded = {};
    const keys = Object.keys(this.#matchResult[0][this.routeIndex]?.[1] ?? {});
    for (const key of keys) {
      const value = this.#getParamValue(this.#matchResult[0][this.routeIndex][1][key]);
      if (value !== void 0) decoded[key] = tryDecodeURIComponent(value);
    }
    return decoded;
  }
  #getParamValue(paramKey) {
    return this.#matchResult[1] ? this.#matchResult[1][paramKey] : paramKey;
  }
  query(key) {
    return getQueryParam(this.url, key);
  }
  queries(key) {
    return getQueryParams(this.url, key);
  }
  header(name) {
    if (name) return this.raw.headers.get(name) ?? void 0;
    const headerData = /* @__PURE__ */ Object.create(null);
    this.raw.headers.forEach((value, key) => {
      headerData[key] = value;
    });
    return headerData;
  }
  async parseBody(options) {
    return parseBody(this, options);
  }
  #cachedBody = (key) => {
    const { bodyCache, raw: raw2 } = this;
    const cachedBody = bodyCache[key];
    if (cachedBody) return cachedBody;
    for (const anyCachedKey in bodyCache) return bodyCache[anyCachedKey].then((body) => {
      if (anyCachedKey === "json") body = JSON.stringify(body);
      const contentType2 = anyCachedKey === "formData" ? void 0 : raw2.headers.get("content-type");
      return new Response(body, { headers: contentType2 ? { "Content-Type": contentType2 } : void 0 })[key]();
    });
    return bodyCache[key] = raw2[key]();
  };
  /**
  * `.json()` can parse Request body of type `application/json`
  *
  * @see {@link https://hono.dev/docs/api/request#json}
  *
  * @example
  * ```ts
  * app.post('/entry', async (c) => {
  *   const body = await c.req.json()
  * })
  * ```
  */
  json() {
    return this.#cachedBody("text").then((text) => JSON.parse(text));
  }
  /**
  * `.text()` can parse Request body of type `text/plain`
  *
  * @see {@link https://hono.dev/docs/api/request#text}
  *
  * @example
  * ```ts
  * app.post('/entry', async (c) => {
  *   const body = await c.req.text()
  * })
  * ```
  */
  text() {
    return this.#cachedBody("text");
  }
  /**
  * `.arrayBuffer()` parse Request body as an `ArrayBuffer`
  *
  * @see {@link https://hono.dev/docs/api/request#arraybuffer}
  *
  * @example
  * ```ts
  * app.post('/entry', async (c) => {
  *   const body = await c.req.arrayBuffer()
  * })
  * ```
  */
  arrayBuffer() {
    return this.#cachedBody("arrayBuffer");
  }
  /**
  * `.bytes()` parses the request body as a `Uint8Array`.
  *
  * @see {@link https://hono.dev/docs/api/request#bytes}
  *
  * @example
  * ```ts
  * app.post('/entry', async (c) => {
  *   const body = await c.req.bytes()
  * })
  * ```
  */
  bytes() {
    return this.#cachedBody("arrayBuffer").then((buffer) => new Uint8Array(buffer));
  }
  /**
  * Parses the request body as a `Blob`.
  * @example
  * ```ts
  * app.post('/entry', async (c) => {
  *   const body = await c.req.blob();
  * });
  * ```
  * @see https://hono.dev/docs/api/request#blob
  */
  blob() {
    return this.#cachedBody("blob");
  }
  /**
  * Parses the request body as `FormData`.
  * @example
  * ```ts
  * app.post('/entry', async (c) => {
  *   const body = await c.req.formData();
  * });
  * ```
  * @see https://hono.dev/docs/api/request#formdata
  */
  formData() {
    return this.#cachedBody("formData");
  }
  /**
  * Adds validated data to the request.
  *
  * @param target - The target of the validation.
  * @param data - The validated data to add.
  */
  addValidatedData(target, data) {
    (this.#validatedData ??= {})[target] = data;
  }
  valid(target) {
    return this.#validatedData?.[target];
  }
  /**
  * `.url` can get the request url strings.
  *
  * @see {@link https://hono.dev/docs/api/request#url}
  *
  * @example
  * ```ts
  * app.get('/about/me', (c) => {
  *   const url = c.req.url // `http://localhost:8787/about/me`
  *   ...
  * })
  * ```
  */
  get url() {
    return this.raw.url;
  }
  /**
  * `.method` can get the method name of the request.
  *
  * @see {@link https://hono.dev/docs/api/request#method}
  *
  * @example
  * ```ts
  * app.get('/about/me', (c) => {
  *   const method = c.req.method // `GET`
  * })
  * ```
  */
  get method() {
    return this.raw.method;
  }
  get [GET_MATCH_RESULT]() {
    return this.#matchResult;
  }
  /**
  * `.matchedRoutes` can return a matched route in the handler
  *
  * @deprecated
  *
  * Use matchedRoutes helper defined in "hono/route" instead.
  *
  * @see {@link https://hono.dev/docs/api/request#matchedroutes}
  *
  * @example
  * ```ts
  * app.use('*', async function logger(c, next) {
  *   await next()
  *   c.req.matchedRoutes.forEach(({ handler, method, path }, i) => {
  *     const name = handler.name || (handler.length < 2 ? '[handler]' : '[middleware]')
  *     console.log(
  *       method,
  *       ' ',
  *       path,
  *       ' '.repeat(Math.max(10 - path.length, 0)),
  *       name,
  *       i === c.req.routeIndex ? '<- respond from here' : ''
  *     )
  *   })
  * })
  * ```
  */
  get matchedRoutes() {
    return this.#matchResult[0].map(([[, route]]) => route);
  }
  /**
  * `.routePath` can retrieve the path registered within the handler
  *
  * @deprecated
  *
  * Use routePath helper defined in "hono/route" instead.
  *
  * @see {@link https://hono.dev/docs/api/request#routepath}
  *
  * @example
  * ```ts
  * app.get('/posts/:id', (c) => {
  *   return c.json({ path: c.req.routePath })
  * })
  * ```
  */
  get routePath() {
    return this.#matchResult[0].map(([[, route]]) => route)[this.routeIndex].path;
  }
};

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/hono/dist/utils/html.js
var HtmlEscapedCallbackPhase = {
  Stringify: 1,
  BeforeStream: 2,
  Stream: 3
};
var raw = (value, callbacks) => {
  const escapedString = new String(value);
  escapedString.isEscaped = true;
  escapedString.callbacks = callbacks;
  return escapedString;
};
var resolveCallback = async (str, phase, preserveCallbacks, context, buffer) => {
  if (typeof str === "object" && !(str instanceof String)) {
    if (!(str instanceof Promise)) str = str.toString();
    if (str instanceof Promise) str = await str;
  }
  const callbacks = str.callbacks;
  if (!callbacks?.length) return Promise.resolve(str);
  if (buffer) buffer[0] += str;
  else buffer = [str];
  const resStr = Promise.all(callbacks.map((c) => c({
    phase,
    buffer,
    context
  }))).then((res) => Promise.all(res.filter(Boolean).map((str2) => resolveCallback(str2, phase, false, context, buffer))).then(() => buffer[0]));
  if (preserveCallbacks) return raw(await resStr, callbacks);
  else return resStr;
};

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/hono/dist/context.js
var TEXT_PLAIN = "text/plain; charset=UTF-8";
var setDefaultContentType = (contentType2, headers) => {
  return {
    "Content-Type": contentType2,
    ...headers
  };
};
var createResponseInstance = (body, init) => new Response(body, init);
var Context = class {
  #rawRequest;
  #req;
  /**
  * `.env` can get bindings (environment variables, secrets, KV namespaces, D1 database, R2 bucket etc.) in Cloudflare Workers.
  *
  * @see {@link https://hono.dev/docs/api/context#env}
  *
  * @example
  * ```ts
  * // Environment object for Cloudflare Workers
  * app.get('*', async c => {
  *   const counter = c.env.COUNTER
  * })
  * ```
  */
  env = {};
  #var;
  finalized = false;
  /**
  * `.error` can get the error object from the middleware if the Handler throws an error.
  *
  * @see {@link https://hono.dev/docs/api/context#error}
  *
  * @example
  * ```ts
  * app.use('*', async (c, next) => {
  *   await next()
  *   if (c.error) {
  *     // do something...
  *   }
  * })
  * ```
  */
  error;
  #status;
  #executionCtx;
  #res;
  #layout;
  #renderer;
  #notFoundHandler;
  #preparedHeaders;
  #matchResult;
  #path;
  /**
  * Creates an instance of the Context class.
  *
  * @param req - The Request object.
  * @param options - Optional configuration options for the context.
  */
  constructor(req, options) {
    this.#rawRequest = req;
    if (options) {
      this.#executionCtx = options.executionCtx;
      this.env = options.env;
      this.#notFoundHandler = options.notFoundHandler;
      this.#path = options.path;
      this.#matchResult = options.matchResult;
    }
  }
  /**
  * `.req` is the instance of {@link HonoRequest}.
  */
  get req() {
    this.#req ??= new HonoRequest(this.#rawRequest, this.#path, this.#matchResult);
    return this.#req;
  }
  /**
  * @see {@link https://hono.dev/docs/api/context#event}
  * The FetchEvent associated with the current request.
  *
  * @throws Will throw an error if the context does not have a FetchEvent.
  */
  get event() {
    if (this.#executionCtx && "respondWith" in this.#executionCtx) return this.#executionCtx;
    else throw Error("This context has no FetchEvent");
  }
  /**
  * @see {@link https://hono.dev/docs/api/context#executionctx}
  * The ExecutionContext associated with the current request.
  *
  * @throws Will throw an error if the context does not have an ExecutionContext.
  */
  get executionCtx() {
    if (this.#executionCtx) return this.#executionCtx;
    else throw Error("This context has no ExecutionContext");
  }
  /**
  * @see {@link https://hono.dev/docs/api/context#res}
  * The Response object for the current request.
  */
  get res() {
    return this.#res ||= createResponseInstance(null, { headers: this.#preparedHeaders ??= new Headers() });
  }
  /**
  * Sets the Response object for the current request.
  *
  * @param _res - The Response object to set.
  */
  set res(_res) {
    if (this.#res && _res) {
      _res = createResponseInstance(_res.body, _res);
      for (const [k, v] of this.#res.headers.entries()) {
        if (k === "content-type") continue;
        if (k === "set-cookie") {
          const cookies = this.#res.headers.getSetCookie();
          _res.headers.delete("set-cookie");
          for (const cookie of cookies) _res.headers.append("set-cookie", cookie);
        } else _res.headers.set(k, v);
      }
    }
    this.#res = _res;
    this.finalized = true;
  }
  /**
  * `.render()` can create a response within a layout.
  *
  * @see {@link https://hono.dev/docs/api/context#render-setrenderer}
  *
  * @example
  * ```ts
  * app.get('/', (c) => {
  *   return c.render('Hello!')
  * })
  * ```
  */
  render = (...args) => {
    this.#renderer ??= (content) => this.html(content);
    return this.#renderer(...args);
  };
  /**
  * Sets the layout for the response.
  *
  * @param layout - The layout to set.
  * @returns The layout function.
  */
  setLayout = (layout) => this.#layout = layout;
  /**
  * Gets the current layout for the response.
  *
  * @returns The current layout function.
  */
  getLayout = () => this.#layout;
  /**
  * `.setRenderer()` can set the layout in the custom middleware.
  *
  * @see {@link https://hono.dev/docs/api/context#render-setrenderer}
  *
  * @example
  * ```tsx
  * app.use('*', async (c, next) => {
  *   c.setRenderer((content) => {
  *     return c.html(
  *       <html>
  *         <body>
  *           <p>{content}</p>
  *         </body>
  *       </html>
  *     )
  *   })
  *   await next()
  * })
  * ```
  */
  setRenderer = (renderer) => {
    this.#renderer = renderer;
  };
  /**
  * `.header()` can set headers.
  *
  * @see {@link https://hono.dev/docs/api/context#header}
  *
  * @example
  * ```ts
  * app.get('/welcome', (c) => {
  *   // Set headers
  *   c.header('X-Message', 'Hello!')
  *   c.header('Content-Type', 'text/plain')
  *
  *   // Append multiple headers using the append option (e.g. Vary)
  *   c.header('Vary', 'Accept-Encoding', { append: true })
  *   c.header('Vary', 'User-Agent', { append: true })
  *
  *   return c.body('Thank you for coming')
  * })
  * ```
  */
  header = (name, value, options) => {
    if (this.finalized && !this.#res.bodyUsed) this.#res = createResponseInstance(this.#res.body, this.#res);
    const headers = this.#res ? this.#res.headers : this.#preparedHeaders ??= new Headers();
    if (value === void 0) headers.delete(name);
    else if (options?.append) headers.append(name, value);
    else headers.set(name, value);
  };
  status = (status) => {
    this.#status = status;
  };
  /**
  * `.set()` can set the value specified by the key.
  *
  * @see {@link https://hono.dev/docs/api/context#set-get}
  *
  * @example
  * ```ts
  * app.use('*', async (c, next) => {
  *   c.set('message', 'Hono is hot!!')
  *   await next()
  * })
  * ```
  */
  set = (key, value) => {
    this.#var ??= /* @__PURE__ */ new Map();
    this.#var.set(key, value);
  };
  /**
  * `.get()` can use the value specified by the key.
  *
  * @see {@link https://hono.dev/docs/api/context#set-get}
  *
  * @example
  * ```ts
  * app.get('/', (c) => {
  *   const message = c.get('message')
  *   return c.text(`The message is "${message}"`)
  * })
  * ```
  */
  get = (key) => {
    return this.#var ? this.#var.get(key) : void 0;
  };
  /**
  * `.var` can access the value of a variable.
  *
  * @see {@link https://hono.dev/docs/api/context#var}
  *
  * @example
  * ```ts
  * const result = c.var.client.oneMethod()
  * ```
  */
  get var() {
    if (!this.#var) return {};
    return Object.fromEntries(this.#var);
  }
  #newResponse(data, arg, headers) {
    let responseHeaders = this.#res ? new Headers(this.#res.headers) : this.#preparedHeaders;
    if (typeof arg === "object" && arg.headers) {
      responseHeaders ??= new Headers();
      for (const [key, value] of new Headers(arg.headers)) if (key === "set-cookie") responseHeaders.append(key, value);
      else responseHeaders.set(key, value);
    }
    if (headers) {
      if (!responseHeaders) {
        let count = 0;
        for (const k in headers) if (++count > 1 || typeof headers[k] !== "string") {
          responseHeaders = new Headers();
          break;
        }
      }
      if (responseHeaders) for (const k in headers) {
        const v = headers[k];
        if (typeof v === "string") responseHeaders.set(k, v);
        else {
          responseHeaders.delete(k);
          for (const v2 of v) responseHeaders.append(k, v2);
        }
      }
    }
    const status = typeof arg === "number" ? arg : arg?.status ?? this.#status;
    return createResponseInstance(data, {
      status,
      headers: responseHeaders ?? headers
    });
  }
  newResponse = (...args) => this.#newResponse(...args);
  /**
  * `.body()` can return the HTTP response.
  * You can set headers with `.header()` and set HTTP status code with `.status`.
  * This can also be set in `.text()`, `.json()` and so on.
  *
  * @see {@link https://hono.dev/docs/api/context#body}
  *
  * @example
  * ```ts
  * app.get('/welcome', (c) => {
  *   // Set headers
  *   c.header('X-Message', 'Hello!')
  *   c.header('Content-Type', 'text/plain')
  *   // Set HTTP status code
  *   c.status(201)
  *
  *   // Return the response body
  *   return c.body('Thank you for coming')
  * })
  * ```
  */
  body = (data, arg, headers) => this.#newResponse(data, arg, headers);
  /**
  * `.text()` can render text as `Content-Type:text/plain`.
  *
  * @see {@link https://hono.dev/docs/api/context#text}
  *
  * @example
  * ```ts
  * app.get('/say', (c) => {
  *   return c.text('Hello!')
  * })
  * ```
  */
  text = (text, arg, headers) => {
    return !this.#preparedHeaders && !this.#status && !arg && !headers && !this.finalized ? new Response(text) : this.#newResponse(text, arg, setDefaultContentType(TEXT_PLAIN, headers));
  };
  /**
  * `.json()` can render JSON as `Content-Type:application/json`.
  *
  * @see {@link https://hono.dev/docs/api/context#json}
  *
  * @example
  * ```ts
  * app.get('/api', (c) => {
  *   return c.json({ message: 'Hello!' })
  * })
  * ```
  */
  json = (object, arg, headers) => {
    return this.#newResponse(JSON.stringify(object), arg, setDefaultContentType("application/json", headers));
  };
  html = (html, arg, headers) => {
    const res = (html2) => this.#newResponse(html2, arg, setDefaultContentType("text/html; charset=UTF-8", headers));
    return typeof html === "object" ? resolveCallback(html, HtmlEscapedCallbackPhase.Stringify, false, {}).then(res) : res(html);
  };
  /**
  * `.redirect()` can Redirect, default status code is 302.
  *
  * @see {@link https://hono.dev/docs/api/context#redirect}
  *
  * @example
  * ```ts
  * app.get('/redirect', (c) => {
  *   return c.redirect('/')
  * })
  * app.get('/redirect-permanently', (c) => {
  *   return c.redirect('/', 301)
  * })
  * ```
  */
  redirect = (location, status) => {
    const locationString = String(location);
    this.header("Location", !/[^\x00-\xFF]/.test(locationString) ? locationString : encodeURI(locationString));
    return this.newResponse(null, status ?? 302);
  };
  /**
  * `.notFound()` can return the Not Found Response.
  *
  * @see {@link https://hono.dev/docs/api/context#notfound}
  *
  * @example
  * ```ts
  * app.get('/notfound', (c) => {
  *   return c.notFound()
  * })
  * ```
  */
  notFound = () => {
    this.#notFoundHandler ??= () => createResponseInstance();
    return this.#notFoundHandler(this);
  };
};

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/hono/dist/compose.js
var compose = (middleware, onError, onNotFound) => {
  return (context, next) => {
    let index = -1;
    return dispatch(0);
    async function dispatch(i) {
      if (i <= index) throw new Error("next() called multiple times");
      index = i;
      let res;
      let isError = false;
      let handler;
      if (middleware[i]) {
        handler = middleware[i][0][0];
        context.req.routeIndex = i;
      } else handler = i === middleware.length && next || void 0;
      if (handler) try {
        res = await handler(context, () => dispatch(i + 1));
      } catch (err) {
        if (err instanceof Error && onError) {
          context.error = err;
          res = await onError(err, context);
          isError = true;
        } else throw err;
      }
      else if (context.finalized === false && onNotFound) res = await onNotFound(context);
      if (res && (context.finalized === false || isError)) context.res = res;
      return context;
    }
  };
};

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/hono/dist/helper/route/index.js
var matchedRoutes = (c) => c.req[GET_MATCH_RESULT][0].map(([[, route]]) => route);
var routePath = (c, index) => matchedRoutes(c).at(index ?? c.req.routeIndex)?.path ?? "";

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/hono/dist/router.js
var METHODS = [
  "get",
  "post",
  "put",
  "delete",
  "options",
  "patch",
  "query"
];
var MESSAGE_MATCHER_IS_ALREADY_BUILT = "Can not add a route since the matcher is already built.";
var UnsupportedPathError = class extends Error {
};

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/hono/dist/utils/constants.js
var COMPOSED_HANDLER = "__COMPOSED_HANDLER";

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/hono/dist/utils/mount.js
var countTrailingSlashes = (path) => {
  let index = path.length;
  while (index > 0 && path.charCodeAt(index - 1) === 47) index--;
  return path.length - index;
};
var getPathPrefixLength = (c, pathPrefix, routePath2) => {
  if (!/[:*]/.test(pathPrefix)) return pathPrefix.length;
  const path = c.req.path;
  const matchResult = c.req[GET_MATCH_RESULT];
  const paramNames = /* @__PURE__ */ new Set();
  let length = 0;
  for (const part of splitRoutingPath(pathPrefix)) {
    if (part[0] === ":" && part.endsWith("}?")) throw new Error(`mount(): Optional regular expression parameters are not supported in "${routePath2}".`);
    const pattern = getPattern(part);
    if (pattern && pattern !== "*") {
      const name = pattern[1];
      if (paramNames.has(name)) throw new Error(`mount(): Duplicate path parameter "${name}" in "${routePath2}".`);
      paramNames.add(name);
    }
    if (pattern && pattern !== "*" && pattern[2] !== true) {
      const value = matchResult.length === 2 ? matchResult[1][matchResult[0][c.req.routeIndex][1][pattern[1]]] : matchResult[0][c.req.routeIndex][1][pattern[1]];
      length += value.length + 1;
    } else if (pattern || part.endsWith("*")) {
      const end = path.indexOf("/", length + 1);
      length = end === -1 ? path.length : end;
    } else length += part.length + 1;
  }
  return length;
};
var createMountedRequest = (c, pathPrefix, routePath2) => {
  if (/[^/]\*$/.test(routePath2)) throw new Error(`mount(): Wildcard must follow "/" in "${routePath2}".`);
  const prefixLength = getPathPrefixLength(c, pathPrefix, routePath2);
  const path = c.req.path.slice(prefixLength) || "/";
  if (prefixLength > c.req.path.length || path[0] !== "/" || /\/(?:\.|%2e){1,2}(?:\/|$)/i.test(path)) throw new HTTPException(400, { message: "Invalid mounted path" });
  const rawUrl = c.req.raw.url;
  if (/^[^/?#]*\/\/[^/?#\\]*[?#\\]/.test(rawUrl)) throw new HTTPException(400, { message: "Invalid mounted path" });
  const rawPathEnd = rawUrl.search(/[?#]/);
  const rawTrailingSlashes = countTrailingSlashes(rawPathEnd === -1 ? rawUrl : rawUrl.slice(0, rawPathEnd));
  if (rawTrailingSlashes > 1 && countTrailingSlashes(c.req.path) === rawTrailingSlashes - 1) throw new HTTPException(400, { message: "Invalid mounted path" });
  const url = new URL(rawUrl);
  url.pathname = path.replace(/[\\\t\n\r]/g, encodeURIComponent);
  if (path.includes("%")) {
  }
  return new Request(url, c.req.raw);
};

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/hono/dist/hono-base.js
var notFoundHandler = (c) => {
  return c.text("404 Not Found", 404);
};
var errorHandler = (err, c) => {
  if ("getResponse" in err) {
    const res = err.getResponse();
    return c.newResponse(res.body, res);
  }
  console.error(err);
  return c.text("Internal Server Error", 500);
};
var Hono = class Hono2 {
  get;
  post;
  put;
  delete;
  options;
  patch;
  query;
  all;
  on;
  use;
  router;
  getPath;
  _basePath = "/";
  #path = "/";
  routes = [];
  constructor(options = {}) {
    [...METHODS, "all"].forEach((method) => {
      this[method] = (args1, ...args) => {
        const methodName = method.toUpperCase();
        if (typeof args1 === "string") this.#path = args1;
        else this.#addRoute(methodName, this.#path, args1);
        args.forEach((handler) => {
          this.#addRoute(methodName, this.#path, handler);
        });
        return this;
      };
    });
    this.on = (method, path, ...handlers) => {
      for (const p of [path].flat()) {
        this.#path = p;
        for (const m of [method].flat()) {
          const methodName = m.toUpperCase();
          for (const handler of handlers) this.#addRoute(methodName, this.#path, handler);
        }
      }
      return this;
    };
    this.use = (arg1, ...handlers) => {
      if (typeof arg1 === "string") this.#path = arg1;
      else {
        this.#path = "*";
        handlers.unshift(arg1);
      }
      handlers.forEach((handler) => {
        this.#addRoute("ALL", this.#path, handler);
      });
      return this;
    };
    const { strict, ...optionsWithoutStrict } = options;
    Object.assign(this, optionsWithoutStrict);
    this.getPath = strict ?? true ? options.getPath ?? getPath : getPathNoStrict;
  }
  #clone() {
    const clone = new Hono2({
      router: this.router,
      getPath: this.getPath
    });
    clone.errorHandler = this.errorHandler;
    clone.#notFoundHandler = this.#notFoundHandler;
    clone.routes = this.routes;
    return clone;
  }
  #notFoundHandler = notFoundHandler;
  errorHandler = errorHandler;
  /**
  * `.route()` allows grouping other Hono instance in routes.
  *
  * @see {@link https://hono.dev/docs/api/routing#grouping}
  *
  * @param {string} path - base Path
  * @param {Hono} app - other Hono instance
  * @returns {Hono} routed Hono instance
  *
  * @example
  * ```ts
  * const app = new Hono()
  * const app2 = new Hono()
  *
  * app2.get("/user", (c) => c.text("user"))
  * app.route("/api", app2) // GET /api/user
  * ```
  */
  route(path, app2) {
    const subApp = this.basePath(path);
    app2.routes.map((r) => {
      let handler;
      if (app2.errorHandler === errorHandler) handler = r.handler;
      else {
        handler = async (c, next) => (await compose([], app2.errorHandler)(c, () => r.handler(c, next))).res;
        handler[COMPOSED_HANDLER] = r.handler;
      }
      subApp.#addRoute(r.method, r.path, handler, r.basePath);
    });
    return this;
  }
  /**
  * `.basePath()` allows base paths to be specified.
  *
  * @see {@link https://hono.dev/docs/api/routing#base-path}
  *
  * @param {string} path - base Path
  * @returns {Hono} changed Hono instance
  *
  * @example
  * ```ts
  * const api = new Hono().basePath('/api')
  * ```
  */
  basePath(path) {
    const subApp = this.#clone();
    subApp._basePath = mergePath(this._basePath, path);
    return subApp;
  }
  /**
  * `.onError()` handles an error and returns a customized Response.
  *
  * @see {@link https://hono.dev/docs/api/hono#error-handling}
  *
  * @param {ErrorHandler} handler - request Handler for error
  * @returns {Hono} changed Hono instance
  *
  * @example
  * ```ts
  * app.onError((err, c) => {
  *   console.error(`${err}`)
  *   return c.text('Custom Error Message', 500)
  * })
  * ```
  */
  onError = (handler) => {
    this.errorHandler = handler;
    return this;
  };
  /**
  * `.notFound()` allows you to customize a Not Found Response.
  *
  * @see {@link https://hono.dev/docs/api/hono#not-found}
  *
  * @param {NotFoundHandler} handler - request handler for not-found
  * @returns {Hono} changed Hono instance
  *
  * @example
  * ```ts
  * app.notFound((c) => {
  *   return c.text('Custom 404 Message', 404)
  * })
  * ```
  */
  notFound = (handler) => {
    this.#notFoundHandler = handler;
    return this;
  };
  /**
  * `.mount()` allows you to mount applications built with other frameworks into your Hono application.
  *
  * @deprecated Use `mount()` from `hono/mount` instead. `.mount()` will be removed in v5.
  *
  * @see {@link https://hono.dev/docs/api/hono#mount}
  *
  * @param {string} path - base Path
  * @param {Function} applicationHandler - other Request Handler
  * @param {MountOptions} [options] - options of `.mount()`
  * @returns {Hono} mounted Hono instance
  * @throws {Error} If automatic request rewriting encounters duplicate path parameter names or an optional regular expression parameter.
  * @throws {HTTPException} With status 400 if automatic request rewriting cannot safely preserve the routed path.
  *
  * @example
  * ```ts
  * import { Router as IttyRouter } from 'itty-router'
  * import { Hono } from 'hono'
  * // Create itty-router application
  * const ittyRouter = IttyRouter()
  * // GET /itty-router/hello
  * ittyRouter.get('/hello', () => new Response('Hello from itty-router'))
  *
  * const app = new Hono()
  * app.mount('/itty-router', ittyRouter.handle)
  * ```
  *
  * @example
  * ```ts
  * const app = new Hono()
  * // Send the request to another application without modification.
  * app.mount('/app', anotherApp, {
  *   replaceRequest: (req) => req,
  * })
  * ```
  */
  mount(path, applicationHandler, options) {
    let replaceRequest;
    let optionHandler;
    if (options) {
      if (typeof options === "function") optionHandler = options;
      else {
        optionHandler = options.optionHandler;
        if (options.replaceRequest === false) replaceRequest = (request) => request;
        else replaceRequest = options.replaceRequest;
      }
    }
    const getOptions = optionHandler ? (c) => {
      const options2 = optionHandler(c);
      return Array.isArray(options2) ? options2 : [options2];
    } : (c) => {
      let executionContext = void 0;
      try {
        executionContext = c.executionCtx;
      } catch {
      }
      return [c.env, executionContext];
    };
    const defaultReplaceRequest = (c) => {
      const mountedRoutePath = routePath(c);
      return createMountedRequest(c, mountedRoutePath.replace(/\/?\*$/, ""), mountedRoutePath);
    };
    const handler = async (c, next) => {
      const res = await applicationHandler(replaceRequest ? replaceRequest(c.req.raw) : defaultReplaceRequest(c), ...getOptions(c));
      if (res) return res;
      await next();
    };
    this.#addRoute("ALL", mergePath(path, "*"), handler);
    return this;
  }
  #addRoute(method, path, handler, baseRoutePath) {
    path = mergePath(this._basePath, path);
    const r = {
      basePath: baseRoutePath !== void 0 ? mergePath(this._basePath, baseRoutePath) : this._basePath,
      path,
      method,
      handler
    };
    this.router.add(method, path, [handler, r]);
    this.routes.push(r);
  }
  #handleError(err, c) {
    if (err instanceof Error) return this.errorHandler(err, c);
    throw err;
  }
  #dispatch(request, executionCtx, env, method) {
    if (method === "HEAD") return (async () => new Response(null, await this.#dispatch(request, executionCtx, env, "GET")))();
    const path = this.getPath(request, { env });
    const matchResult = this.router.match(method, path);
    const c = new Context(request, {
      path,
      matchResult,
      env,
      executionCtx,
      notFoundHandler: this.#notFoundHandler
    });
    if (matchResult[0].length === 1) {
      let res;
      try {
        res = matchResult[0][0][0][0](c, async () => {
          c.res = await this.#notFoundHandler(c);
        });
      } catch (err) {
        return this.#handleError(err, c);
      }
      return res instanceof Promise ? res.then((resolved) => resolved || (c.finalized ? c.res : this.#notFoundHandler(c))).catch((err) => this.#handleError(err, c)) : res ?? this.#notFoundHandler(c);
    }
    const composed = compose(matchResult[0], this.errorHandler, this.#notFoundHandler);
    return (async () => {
      try {
        const context = await composed(c);
        if (!context.finalized) throw new Error("Context is not finalized. Did you forget to return a Response object or `await next()`?");
        return context.res;
      } catch (err) {
        return this.#handleError(err, c);
      }
    })();
  }
  /**
  * `.fetch()` will be entry point of your app.
  *
  * @see {@link https://hono.dev/docs/api/hono#fetch}
  *
  * @param {Request} request - request Object of request
  * @param {Env} env - env Object
  * @param {ExecutionContext} executionCtx - context of execution
  * @returns {Response | Promise<Response>} response of request
  *
  */
  fetch = (request, ...rest) => {
    return this.#dispatch(request, rest[1], rest[0], request.method);
  };
  /**
  * `.request()` is a useful method for testing.
  * You can pass a URL or pathname to send a GET request.
  * app will return a Response object.
  * ```ts
  * test('GET /hello is ok', async () => {
  *   const res = await app.request('/hello')
  *   expect(res.status).toBe(200)
  * })
  * ```
  * @see https://hono.dev/docs/api/hono#request
  */
  request = (input, requestInit, Env, executionCtx) => {
    if (input instanceof Request) return this.fetch(requestInit ? new Request(input, requestInit) : input, Env, executionCtx);
    input = input.toString();
    return this.fetch(new Request(/^https?:\/\//.test(input) ? input : `http://localhost${mergePath("/", input)}`, requestInit), Env, executionCtx);
  };
  /**
  * `.fire()` automatically adds a global fetch event listener.
  * This can be useful for environments that adhere to the Service Worker API, such as non-ES module Cloudflare Workers.
  * @deprecated
  * Use `fire` from `hono/service-worker` instead.
  * ```ts
  * import { Hono } from 'hono'
  * import { fire } from 'hono/service-worker'
  *
  * const app = new Hono()
  * // ...
  * fire(app)
  * ```
  * @see https://hono.dev/docs/api/hono#fire
  * @see https://developer.mozilla.org/en-US/docs/Web/API/Service_Worker_API
  * @see https://developers.cloudflare.com/workers/reference/migrate-to-module-workers/
  */
  fire = () => {
    addEventListener("fetch", (event) => {
      event.respondWith(this.#dispatch(event.request, event, void 0, event.request.method));
    });
  };
};

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/hono/dist/router/utils.js
var createNullObject = () => /* @__PURE__ */ Object.create(null);

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/hono/dist/router/reg-exp-router/matcher.js
var emptyParam = [];
function match(method, path) {
  const matchers = this.buildAllMatchers();
  const match2 = ((method2, path2) => {
    const matcher = matchers[method2] || matchers["ALL"];
    const staticMatch = matcher[2][path2];
    if (staticMatch) return staticMatch;
    const match3 = path2.match(matcher[0]);
    if (!match3) return [[], emptyParam];
    const index = match3.indexOf("", 1);
    return [matcher[1][index], match3];
  });
  this.match = match2;
  return match2(method, path);
}

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/hono/dist/router/reg-exp-router/node.js
var LABEL_REG_EXP_STR = "[^/]+";
var ONLY_WILDCARD_REG_EXP_STR = "[^]*";
var TAIL_WILDCARD_REG_EXP_STR = "(?:|/[^]*)";
var PATH_ERROR = /* @__PURE__ */ Symbol();
var regExpMetaChars = /* @__PURE__ */ new Set(".\\+*[^]$()");
function compareKey(a, b) {
  if (a.length === 1) return b.length === 1 ? a < b ? -1 : 1 : -1;
  if (b.length === 1) return 1;
  if (a === "[^]*" || a === "(?:|/[^]*)") return b === "[^]*" ? -1 : 1;
  else if (b === "[^]*" || b === "(?:|/[^]*)") return -1;
  if (a === "[^/]+") return 1;
  else if (b === "[^/]+") return -1;
  return a.length === b.length ? a < b ? -1 : 1 : b.length - a.length;
}
var Node = class Node2 {
  #index;
  #varIndex;
  #children = createNullObject();
  insert(tokens, index, paramMap, context, keys) {
    let node = this;
    for (let i = 0, len = tokens.length; i < len; i++) {
      const token = tokens[i];
      const pattern = token.length === 1 ? token === "*" ? i === len - 1 ? [
        "",
        "",
        ONLY_WILDCARD_REG_EXP_STR
      ] : [
        "",
        "",
        LABEL_REG_EXP_STR
      ] : null : token === "/*" ? [
        "",
        "",
        TAIL_WILDCARD_REG_EXP_STR
      ] : token.match(/^\:([^\{\}]+)(?:\{(.+)\})?$/);
      let nextNode;
      if (pattern) {
        const name = pattern[1];
        let regexpStr = pattern[2] || "[^/]+";
        if (name && pattern[2]) {
          if (new RegExp(regexpStr).test("")) throw PATH_ERROR;
          regexpStr = regexpStr.replace(/^\((?!\?:)(?=[^)]+\)$)/, "(?:");
          if (/\((?!\?:)/.test(regexpStr)) throw PATH_ERROR;
          if (regexpStr.length === 1 && regExpMetaChars.has(regexpStr)) throw PATH_ERROR;
        }
        keys.push(regexpStr);
        nextNode = node.#children[regexpStr];
        if (!nextNode) {
          if (regexpStr !== "[^]*" && regexpStr !== "(?:|/[^]*)") {
            for (const k in node.#children) if ((regexpStr.length > 1 || k.length > 1) && k !== "[^]*" && k !== "(?:|/[^]*)") throw PATH_ERROR;
          }
          nextNode = node.#children[regexpStr] = new Node2();
        }
        if (name !== "") {
          nextNode.#varIndex ??= context.varIndex++;
          paramMap.push([name, nextNode.#varIndex]);
        }
      } else {
        keys.push(token);
        nextNode = node.#children[token];
        if (!nextNode) {
          for (const k in node.#children) if (k.length > 1 && k !== "[^]*" && k !== "(?:|/[^]*)") throw PATH_ERROR;
          nextNode = node.#children[token] = new Node2();
        }
      }
      node = nextNode;
    }
    if (node.#index !== void 0) throw PATH_ERROR;
    node.#index = index;
  }
  buildRegExpStr() {
    const strList = Object.keys(this.#children).sort(compareKey).map((k) => {
      const c = this.#children[k];
      const childStr = c.buildRegExpStr();
      return childStr === "" ? "" : (typeof c.#varIndex === "number" ? `(${k})@${c.#varIndex}` : regExpMetaChars.has(k) ? `\\${k}` : k) + childStr;
    }).filter(Boolean);
    if (typeof this.#index === "number" && this.#index !== -1) strList.unshift(`#${this.#index}`);
    if (strList.length === 0) return "";
    if (strList.length === 1) return strList[0];
    return "(?:" + strList.join("|") + ")";
  }
};

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/hono/dist/router/reg-exp-router/trie.js
var Trie = class {
  #context = { varIndex: 0 };
  #root = new Node();
  #index = 0;
  paths = createNullObject();
  insert(path, isStatic) {
    const keys = [];
    if (isStatic) {
      this.#root.insert(path.split(""), -1, [], this.#context, keys);
      this.paths[path] = [
        -1,
        [],
        keys
      ];
      return;
    }
    const paramAssoc = [];
    const groups = [];
    let markedPath = path;
    for (let i = 0; ; ) {
      let replaced = false;
      markedPath = markedPath.replace(/\{(?:\{[\d,]+\}|[^}])+\}/g, (m) => {
        const mark = `@\\${i}`;
        groups[i] = [mark, m];
        i++;
        replaced = true;
        return mark;
      });
      if (!replaced) break;
    }
    const tokens = markedPath.match(/(?::[^\/]+)|(?:\/\*$)|./gs) || [];
    for (let i = groups.length - 1; i >= 0; i--) {
      const [mark] = groups[i];
      for (let j = tokens.length - 1; j >= 0; j--) if (tokens[j].indexOf(mark) !== -1) {
        tokens[j] = tokens[j].replace(mark, groups[i][1]);
        break;
      }
    }
    this.#root.insert(tokens, this.#index, paramAssoc, this.#context, keys);
    this.paths[path] = [
      this.#index++,
      paramAssoc,
      keys
    ];
  }
  buildRegExp() {
    let regexp = this.#root.buildRegExpStr();
    if (regexp === "") return [
      /^$/,
      [],
      []
    ];
    let captureIndex = 0;
    const indexReplacementMap = [];
    const paramReplacementMap = [];
    regexp = regexp.replace(/#(\d+)|@(\d+)|\.\*\$/g, (_, handlerIndex, paramIndex) => {
      if (handlerIndex !== void 0) {
        indexReplacementMap[++captureIndex] = Number(handlerIndex);
        return "$()";
      }
      if (paramIndex !== void 0) {
        paramReplacementMap[Number(paramIndex)] = ++captureIndex;
        return "";
      }
      return "";
    });
    return [
      new RegExp(`^${regexp}`),
      indexReplacementMap,
      paramReplacementMap
    ];
  }
};

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/hono/dist/router/reg-exp-router/router.js
function endsWithWildcard(keys) {
  const tail = keys[keys.length - 1];
  return tail === "[^]*" || tail === "(?:|/[^]*)";
}
function covers(wildcard, target) {
  const last = wildcard.length - 1;
  for (let i = 0; i < last; i++) if (wildcard[i] !== target[i]) return false;
  return wildcard[last] === "[^]*" || target.length === last || target[last] === "/";
}
var RegExpRouter = class {
  name = "RegExpRouter";
  #handlers;
  #tries;
  constructor() {
    this.#handlers = { ["ALL"]: [] };
    this.#tries = { ["ALL"]: new Trie() };
  }
  #insertPath(method, path) {
    try {
      this.#tries[method].insert(path, !/\*|\/:/.test(path));
    } catch (e) {
      throw e === PATH_ERROR ? new UnsupportedPathError(path) : e;
    }
  }
  add(method, path, handler) {
    const handlers = this.#handlers;
    if (!handlers) throw new Error(MESSAGE_MATCHER_IS_ALREADY_BUILT);
    const tries = this.#tries;
    if (!handlers[method]) {
      tries[method] = new Trie();
      handlers[method] = [...handlers["ALL"]];
      for (const p in tries["ALL"].paths) this.#insertPath(method, p);
    }
    if (path === "/*") path = "*";
    const methods = method === "ALL" ? Object.keys(handlers) : [method];
    const paths = checkOptionalParameter(path) || [path];
    for (const path2 of paths) for (const m of methods) {
      if (!tries[m].paths[path2]) this.#insertPath(m, path2);
      handlers[m].push([handler, path2]);
    }
  }
  match = match;
  buildAllMatchers() {
    const matchers = createNullObject();
    for (const method of Object.keys(this.#handlers)) matchers[method] = this.#buildMatcher(method);
    this.#handlers = this.#tries = void 0;
    return matchers;
  }
  #buildMatcher(method) {
    const handlers = this.#handlers[method];
    const trie = this.#tries[method];
    const staticMap = createNullObject();
    const handlerData = [];
    const [regexp, indexReplacementMap, paramReplacementMap] = trie.buildRegExp();
    const own = createNullObject();
    const entries2 = handlers.map(([h, p], i) => {
      (own[p] ??= []).push(i);
      return [h, trie.paths[p][1].reduceRight((map, [key, varIndex]) => {
        map[key] = paramReplacementMap[varIndex];
        return map;
      }, createNullObject())];
    });
    const wildcards = Object.keys(own).filter((p) => endsWithWildcard(trie.paths[p][2]));
    for (const path in trie.paths) {
      const [index, , keys] = trie.paths[path];
      const indexes = [...own[path]];
      for (const p of wildcards) if (p !== path && covers(trie.paths[p][2], keys)) indexes.push(...own[p]);
      const data = indexes.sort((a, b) => a - b).map((i) => entries2[i]);
      if (index === -1) {
        const last = Math.max(-1, ...data.flatMap(([, map]) => Object.values(map)));
        staticMap[path] = [data, last === -1 ? emptyParam : path.match(regexp).slice(0, last + 1)];
      } else handlerData[index] = data;
    }
    return [
      regexp,
      indexReplacementMap.map((i) => handlerData[i]),
      staticMap
    ];
  }
};

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/hono/dist/router/smart-router/router.js
var SmartRouter = class {
  name = "SmartRouter";
  #routers = [];
  #routes = [];
  constructor(init) {
    this.#routers = init.routers;
  }
  add(method, path, handler) {
    if (!this.#routes) throw new Error(MESSAGE_MATCHER_IS_ALREADY_BUILT);
    this.#routes.push([
      method,
      path,
      handler
    ]);
  }
  match(method, path) {
    if (!this.#routes) throw new Error("Fatal error");
    const routers = this.#routers;
    const routes = this.#routes;
    const len = routers.length;
    let i = 0;
    let res;
    for (; i < len; i++) {
      const router = routers[i];
      try {
        for (let i2 = 0, len2 = routes.length; i2 < len2; i2++) router.add(...routes[i2]);
        res = router.match(method, path);
      } catch (e) {
        if (e instanceof UnsupportedPathError) continue;
        throw e;
      }
      this.match = router.match.bind(router);
      this.#routers = [router];
      this.#routes = void 0;
      break;
    }
    if (i === len) throw new Error("Fatal error");
    this.name = `SmartRouter + ${this.activeRouter.name}`;
    return res;
  }
  get activeRouter() {
    if (this.#routes || this.#routers.length !== 1) throw new Error("No active router has been determined yet.");
    return this.#routers[0];
  }
};

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/hono/dist/router/trie-router/node.js
var emptyParams = createNullObject();
var order = 0;
var Node3 = class Node4 {
  #methods = [];
  #children = createNullObject();
  #patterns = [];
  #pattern;
  #params = emptyParams;
  insert(method, path, handler) {
    let curNode = this;
    const parts = splitRoutingPath(path);
    const possibleKeys = /* @__PURE__ */ new Set();
    let i = 0;
    for (const p of parts) {
      const nextP = parts[++i];
      const pattern = getPattern(p, nextP) || (nextP === void 0 && p && p.indexOf("*") === p.length - 1 ? p : null);
      const isParam = Array.isArray(pattern);
      const key = isParam ? pattern[0] : pattern || p;
      const child = curNode.#children[key] ||= new Node4();
      if (pattern && !child.#pattern) {
        child.#pattern = pattern;
        curNode.#patterns.push(child);
      }
      curNode = child;
      if (isParam) possibleKeys.add(pattern[1]);
    }
    curNode.#methods.push({ [method]: {
      handler,
      possibleKeys: [...possibleKeys],
      score: ++order
    } });
  }
  #pushHandlerSets(handlerSets, node, method, nodeParams, params) {
    for (let i = 0, len = node.#methods.length; i < len; i++) {
      const m = node.#methods[i];
      const handlerSet = m[method] || m["ALL"];
      if (handlerSet) {
        handlerSet.params = createNullObject();
        handlerSets.push(handlerSet);
        for (let i2 = 0, len2 = handlerSet.possibleKeys.length; i2 < len2; i2++) {
          const key = handlerSet.possibleKeys[i2];
          handlerSet.params[key] = params?.[key] && !i2 ? params[key] : nodeParams[key] ?? params?.[key];
        }
      }
    }
  }
  search(method, path) {
    const handlerSets = [];
    this.#params = emptyParams;
    let curNodes = [this];
    const parts = splitPath(path);
    const curNodesQueue = [];
    const len = parts.length;
    let partOffsets = null;
    for (let i = 0; i < len; i++) {
      const part = parts[i];
      const isLast = i === len - 1;
      const tempNodes = [];
      for (let j = 0, len2 = curNodes.length; j < len2; j++) {
        const node = curNodes[j];
        const nextNode = node.#children[part];
        if (nextNode) {
          nextNode.#params = node.#params;
          if (isLast) {
            if (nextNode.#children["*"]) this.#pushHandlerSets(handlerSets, nextNode.#children["*"], method, node.#params);
            this.#pushHandlerSets(handlerSets, nextNode, method, node.#params);
          } else tempNodes.push(nextNode);
        }
        for (const child of node.#patterns) {
          const pattern = child.#pattern;
          const params = node.#params === emptyParams ? {} : { ...node.#params };
          if (typeof pattern === "string") {
            if (pattern === "*" || part.startsWith(pattern.slice(0, -1))) {
              this.#pushHandlerSets(handlerSets, child, method, node.#params);
              if (pattern === "*") {
                child.#params = params;
                tempNodes.push(child);
              }
            }
            continue;
          }
          const [, name, matcher] = pattern;
          if (!part && matcher === true) continue;
          if (matcher !== true) {
            if (!partOffsets) {
              partOffsets = [];
              let offset = path[0] === "/" ? 1 : 0;
              for (let p = 0; p < len; p++) {
                partOffsets[p] = offset;
                offset += parts[p].length + 1;
              }
            }
            const restPathString = path.slice(partOffsets[i]);
            const m = matcher.exec(restPathString);
            if (m) {
              if (!Object.hasOwn(params, name)) params[name] = m[0];
              this.#pushHandlerSets(handlerSets, child, method, node.#params, params);
              if (m[0].length === restPathString.length && child.#children["*"]) this.#pushHandlerSets(handlerSets, child.#children["*"], method, node.#params, params);
              for (const _ in child.#children) {
                child.#params = params;
                const componentCount = m[0].match(/\//g)?.length ?? 0;
                (curNodesQueue[componentCount] ||= []).push(child);
                break;
              }
              continue;
            }
          }
          if (matcher === true || matcher.test(part)) {
            if (!Object.hasOwn(params, name)) params[name] = part;
            if (isLast) {
              this.#pushHandlerSets(handlerSets, child, method, params, node.#params);
              if (child.#children["*"]) this.#pushHandlerSets(handlerSets, child.#children["*"], method, params, node.#params);
            } else {
              child.#params = params;
              tempNodes.push(child);
            }
          }
        }
      }
      const shifted = curNodesQueue.shift();
      curNodes = shifted ? tempNodes.concat(shifted) : tempNodes;
    }
    if (handlerSets[1]) handlerSets.sort((a, b) => {
      return a.score - b.score;
    });
    return [handlerSets.map(({ handler, params }) => [handler, params])];
  }
};

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/hono/dist/router/trie-router/router.js
var TrieRouter = class {
  name = "TrieRouter";
  #node = new Node3();
  add(method, path, handler) {
    for (const result of checkOptionalParameter(path) || [path]) this.#node.insert(method, result, handler);
  }
  match(method, path) {
    return this.#node.search(method, path);
  }
};

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/hono/dist/hono.js
var Hono3 = class extends Hono {
  /**
  * Creates an instance of the Hono class.
  *
  * @param options - Optional configuration options for the Hono instance.
  */
  constructor(options = {}) {
    super(options);
    this.router = options.router ?? new SmartRouter({ routers: [new RegExpRouter(), new TrieRouter()] });
  }
};

// ../../usr/local/lib/node_modules/@iskra/apps/dist/app-api-invocation.js
import { createHash as createHash2, timingSafeEqual as timingSafeEqual2 } from "node:crypto";

// ../../usr/local/lib/node_modules/@iskra/apps/dist/app-api-sqlite.js
import { constants as constants2, DatabaseSync } from "node:sqlite";

// ../../usr/local/lib/node_modules/@iskra/apps/dist/app-api.js
var operationPattern2 = new RegExp(appApiProfile.operation_pattern);

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/@hono/node-server/dist/utils/stream.mjs
import { Readable as Readable2 } from "node:stream";
import { versions } from "node:process";
var pr54206Applied = () => {
  const [major, minor] = versions.node.split(".").map((component) => parseInt(component));
  return major >= 23 || major === 22 && minor >= 7 || major === 20 && minor >= 18;
};
var useReadableToWeb = pr54206Applied();
var createStreamBody = (stream, useNativeReadableToWeb = useReadableToWeb) => {
  if (useNativeReadableToWeb) return Readable2.toWeb(stream);
  let controller;
  let settled = false;
  const cleanup = () => {
    stream.off("data", onData);
    stream.off("error", onError);
    stream.off("end", onTerminate);
    stream.off("close", onTerminate);
  };
  const settle = (callback) => {
    if (settled) return;
    settled = true;
    cleanup();
    callback?.();
  };
  const onData = (chunk) => {
    if (settled || !controller) return;
    controller.enqueue(chunk);
    if ((controller.desiredSize ?? 0) <= 0) stream.pause();
  };
  const onError = (error) => {
    settle(() => {
      controller?.error(error);
    });
  };
  const onTerminate = () => {
    settle(() => {
      controller?.close();
    });
  };
  return new ReadableStream({
    start(streamController) {
      controller = streamController;
      stream.on("data", onData);
      stream.on("error", onError);
      stream.on("end", onTerminate);
      stream.on("close", onTerminate);
      stream.pause();
    },
    pull() {
      if (!settled) stream.resume();
    },
    cancel() {
      settle();
      const ignoreError = () => {
      };
      stream.on("error", ignoreError);
      stream.once("close", () => stream.off("error", ignoreError));
      stream.destroy();
    }
  });
};

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/hono/dist/utils/mime.js
var getMimeType = (filename, mimes = baseMimes) => {
  const match2 = filename.match(/\.([a-zA-Z0-9]+?)$/);
  if (!match2) return;
  return mimes[match2[1].toLowerCase()];
};
var baseMimes = {
  aac: "audio/aac",
  avi: "video/x-msvideo",
  avif: "image/avif",
  av1: "video/av1",
  bin: "application/octet-stream",
  bmp: "image/bmp",
  css: "text/css; charset=utf-8",
  csv: "text/csv; charset=utf-8",
  eot: "application/vnd.ms-fontobject",
  epub: "application/epub+zip",
  gif: "image/gif",
  gz: "application/gzip",
  htm: "text/html; charset=utf-8",
  html: "text/html; charset=utf-8",
  ico: "image/x-icon",
  ics: "text/calendar; charset=utf-8",
  jpeg: "image/jpeg",
  jpg: "image/jpeg",
  js: "text/javascript; charset=utf-8",
  json: "application/json",
  jsonld: "application/ld+json",
  map: "application/json",
  mid: "audio/x-midi",
  midi: "audio/x-midi",
  mjs: "text/javascript; charset=utf-8",
  mp3: "audio/mpeg",
  mp4: "video/mp4",
  mpeg: "video/mpeg",
  oga: "audio/ogg",
  ogv: "video/ogg",
  ogx: "application/ogg",
  opus: "audio/opus",
  otf: "font/otf",
  pdf: "application/pdf",
  png: "image/png",
  rtf: "application/rtf",
  svg: "image/svg+xml; charset=utf-8",
  tif: "image/tiff",
  tiff: "image/tiff",
  ts: "video/mp2t",
  ttf: "font/ttf",
  txt: "text/plain; charset=utf-8",
  wasm: "application/wasm",
  webm: "video/webm",
  weba: "audio/webm",
  webmanifest: "application/manifest+json",
  webp: "image/webp",
  woff: "font/woff",
  woff2: "font/woff2",
  xhtml: "application/xhtml+xml; charset=utf-8",
  xml: "application/xml; charset=utf-8",
  zip: "application/zip",
  "3gp": "video/3gpp",
  "3g2": "video/3gpp2",
  gltf: "model/gltf+json",
  glb: "model/gltf-binary"
};

// ../../usr/local/lib/node_modules/@iskra/apps/node_modules/@hono/node-server/dist/serve-static.mjs
import { createReadStream, existsSync, statSync } from "node:fs";
import { join } from "node:path";
var COMPRESSIBLE_CONTENT_TYPE_REGEX = /^\s*(?:text\/[^;\s]+|application\/(?:javascript|json|xml|xml-dtd|ecmascript|dart|postscript|rtf|tar|toml|vnd\.dart|vnd\.ms-fontobject|vnd\.ms-opentype|wasm|x-httpd-php|x-javascript|x-ns-proxy-autoconfig|x-sh|x-tar|x-virtualbox-hdd|x-virtualbox-ova|x-virtualbox-ovf|x-virtualbox-vbox|x-virtualbox-vdi|x-virtualbox-vhd|x-virtualbox-vmdk|x-www-form-urlencoded)|font\/(?:otf|ttf)|image\/(?:bmp|vnd\.adobe\.photoshop|vnd\.microsoft\.icon|vnd\.ms-dds|x-icon|x-ms-bmp)|message\/rfc822|model\/gltf-binary|x-shader\/x-fragment|x-shader\/x-vertex|[^;\s]+?\+(?:json|text|xml|yaml))(?:[;\s]|$)/i;
var ENCODINGS = {
  br: ".br",
  zstd: ".zst",
  gzip: ".gz"
};
var ENCODINGS_ORDERED_KEYS = Object.keys(ENCODINGS);
var getStats = (path) => {
  let stats;
  try {
    stats = statSync(path);
  } catch {
  }
  return stats;
};
var BYTE_RANGE_PATTERN = /^(?:bytes=)?(?!-$)(\d*)-(\d*)$/;
var parseByteRange = (range) => {
  const match2 = range.match(BYTE_RANGE_PATTERN);
  if (!match2) return;
  const [, start, end] = match2;
  if (start === "") return {
    type: "suffix",
    length: Number(end)
  };
  if (end === "") return {
    type: "open-ended",
    start: Number(start)
  };
  return {
    type: "bounded",
    start: Number(start),
    end: Number(end)
  };
};
var resolveByteRange = (spec, size) => {
  if (size === 0) return;
  if (spec.type === "suffix") {
    if (spec.length === 0) return;
    return {
      start: Math.max(size - spec.length, 0),
      end: size - 1
    };
  }
  const end = spec.type === "bounded" ? Math.min(spec.end, size - 1) : size - 1;
  if (spec.start >= size || spec.start > end) return;
  return {
    start: spec.start,
    end
  };
};
var tryDecode2 = (str, decoder) => {
  try {
    return decoder(str);
  } catch {
    return str.replace(/(?:%[0-9A-Fa-f]{2})+/g, (match2) => {
      try {
        return decoder(match2);
      } catch {
        return match2;
      }
    });
  }
};
var tryDecodeURI = (str) => tryDecode2(str, decodeURI);
var serveStatic = (options = { root: "" }) => {
  const root = options.root || "";
  const optionPath = options.path;
  if (root !== "" && !existsSync(root)) console.error(`serveStatic: root path '${root}' is not found, are you sure it's correct?`);
  return async (c, next) => {
    if (c.finalized) return next();
    if (c.req.method !== "GET" && c.req.method !== "HEAD") return next();
    let filename;
    if (optionPath) filename = optionPath;
    else try {
      if (!options.allowPercentInPath && c.req.path.includes("%")) throw new Error();
      filename = tryDecodeURI(c.req.path);
      if (/(?:^|[\/\\])\.{1,2}(?:$|[\/\\])|[\/\\]{2,}|\\/.test(filename)) throw new Error();
    } catch {
      await options.onNotFound?.(c.req.path, c);
      return next();
    }
    let path = join(root, !optionPath && options.rewriteRequestPath ? options.rewriteRequestPath(filename, c) : filename);
    let stats = getStats(path);
    if (stats && stats.isDirectory()) {
      const indexFile = options.index ?? "index.html";
      path = join(path, indexFile);
      stats = getStats(path);
    }
    if (!stats) {
      await options.onNotFound?.(path, c);
      return next();
    }
    const mimeType = getMimeType(path);
    c.header("Content-Type", mimeType || "application/octet-stream");
    if (options.precompressed && (!mimeType || mimeType === "application/octet-stream" || COMPRESSIBLE_CONTENT_TYPE_REGEX.test(mimeType))) {
      const acceptEncodingSet = new Set(c.req.header("Accept-Encoding")?.split(",").map((encoding) => encoding.trim()));
      for (const encoding of ENCODINGS_ORDERED_KEYS) {
        if (!acceptEncodingSet.has(encoding)) continue;
        const precompressedStats = getStats(path + ENCODINGS[encoding]);
        if (precompressedStats) {
          c.header("Content-Encoding", encoding);
          c.header("Vary", "Accept-Encoding", { append: true });
          stats = precompressedStats;
          path = path + ENCODINGS[encoding];
          break;
        }
      }
    }
    let result;
    const size = stats.size;
    const range = c.req.header("range") || "";
    c.header("Last-Modified", stats.mtime.toUTCString());
    if (c.req.method === "HEAD") {
      c.header("Content-Length", size.toString());
      c.status(200);
      result = c.body(null);
    } else if (!range) {
      c.header("Content-Length", size.toString());
      result = c.body(createStreamBody(createReadStream(path)), 200);
    } else {
      c.header("Accept-Ranges", "bytes");
      const resolvedRange = resolveByteRange(parseByteRange(range) ?? {
        type: "open-ended",
        start: 0
      }, size);
      if (!resolvedRange) {
        c.header("Content-Range", `bytes */${size}`);
        result = c.body(null, 416);
      } else {
        const { start, end } = resolvedRange;
        const chunkSize = end - start + 1;
        const stream = createReadStream(path, {
          start,
          end
        });
        c.header("Content-Length", chunkSize.toString());
        c.header("Content-Range", `bytes ${start}-${end}/${size}`);
        result = c.body(createStreamBody(stream), 206);
      }
    }
    await options.onFound?.(path, c);
    return result;
  };
};

// src/builtin-series.ts
var BUILTIN = {
  label: "Binance BTCUSDT, 15m",
  source: "Binance spot REST /api/v3/klines",
  symbol: "BTCUSDT",
  intervalMinutes: 15,
  startAt: 17866017e5,
  bars: 11e3,
  lastClose: 43341.04,
  firstClose: 63826.38,
  fetchedAt: "2026-12-05"
};
var CLOSES = `
  63826.38,63760.89,63942.35,63878.02,63899.21,63875.52,63865.84,63836.00,63784.61,63801.99,63766.80,63620.01,
  63657.73,63700.48,63782.64,63621.06,63628.01,63637.37,63651.19,63622.97,63442.64,63465.66,63484.30,63563.45,
  63582.11,63587.16,63697.76,63743.66,63607.68,63807.92,63724.00,63812.01,63810.47,63960.00,63859.45,63826.21,
  63627.15,63727.29,63420.01,63464.29,63361.48,62996.00,63160.13,63129.78,63184.60,63244.70,63144.38,63209.63,
  63120.01,63200.00,63310.00,63406.17,63418.24,63415.28,63407.99,63414.25,63453.32,63417.95,63415.55,63432.58,
  63455.59,63450.12,63474.00,63612.66,63619.99,63554.97,63530.01,63478.01,63479.52,63459.97,63490.86,63503.24,
  63444.34,63526.01,63541.45,63507.83,63486.09,63557.99,63575.86,63568.83,63487.54,63516.42,63465.39,63492.11,
  63464.00,63380.10,63310.00,63408.26,63423.50,63389.99,63372.56,63337.22,63322.65,63350.01,63379.83,63294.52,
  63183.87,63180.53,62974.14,63072.00,63103.18,63024.42,62920.78,62913.54,62781.17,62843.49,62940.01,62877.04,
  62794.98,62763.78,62792.75,62861.17,62888.45,62874.84,62814.14,62859.80,62894.78,62896.30,62868.83,62824.77,
  62891.99,62761.96,62741.69,62688.43,62782.56,62718.39,62668.00,62610.00,62673.25,62746.02,62620.01,62705.55,
  62855.32,63006.14,62990.95,63043.30,63118.52,63210.31,63133.48,63179.76,63202.00,63109.97,63013.69,63004.00,
  63037.82,62972.02,62930.01,62859.26,62929.10,62982.99,62968.05,62974.76,62949.74,62912.51,62907.59,62904.00,
  62892.71,62889.01,62928.49,62833.33,62823.99,62883.99,62886.88,62929.99,62948.11,63008.89,63043.56,63012.37,
  63010.00,63019.98,63019.88,63012.89,63034.00,63030.00,63045.13,63051.99,63102.57,63121.12,63134.41,63154.00,
  63091.75,63064.34,63051.25,63099.99,63124.57,63151.64,63122.00,63149.54,63124.54,63075.07,63089.00,63037.76,
  63036.50,63069.29,63114.68,63134.83,63076.75,63079.93,63075.43,63061.88,63052.71,63020.01,62935.72,62956.64,
  62981.37,63026.61,63030.38,63018.81,63019.99,63035.99,63046.10,63030.00,63032.54,63047.77,63022.01,62986.37,
  62987.26,62960.47,63050.13,63073.14,63036.01,63031.43,63060.35,63055.01,63040.00,63040.00,63040.00,63040.01,
  63073.55,63115.59,63100.55,63083.03,63121.59,63096.60,63096.63,63096.59,63070.50,63070.49,63070.50,63097.16,
  63050.05,63050.06,63057.58,63086.60,63101.31,63115.58,63126.08,63078.62,63078.63,63081.17,63103.29,63104.56,
  63154.97,63168.17,63159.04,63150.00,63152.62,63158.80,63135.52,63134.00,63112.00,63102.75,63086.01,63071.74,
  63071.75,63070.00,63085.82,63052.25,63059.68,63066.94,63084.78,63024.22,63115.01,63151.58,63121.91,63122.98,
  63119.99,63124.03,63130.00,63134.72,63153.56,63116.90,63090.01,63093.99,63070.01,63053.27,63069.43,63044.00,
  63072.32,63058.48,63069.31,63054.34,63061.02,63061.03,63061.02,63064.10,63079.76,63072.42,63072.42,63072.43,
  63072.42,63000.00,62992.69,62987.79,63013.62,63008.57,63008.57,63006.54,62981.95,62999.63,63013.66,63025.39,
  63025.36,62997.77,63021.98,63063.34,63063.00,63067.01,63060.01,63063.04,63080.01,63100.89,63102.85,63110.25,
  63110.26,63114.02,63146.39,63207.99,63324.50,63290.01,63260.01,63219.99,63190.00,63126.00,63159.30,63140.00,
  63157.44,63145.14,63140.06,63182.01,63219.99,63157.91,63108.81,63135.97,63094.58,63071.58,63067.79,63057.99,
  63032.00,62939.59,62929.61,62922.44,62845.22,62790.00,62913.70,62842.70,62846.00,62898.12,62900.00,62909.53,
  62866.02,62947.84,62917.54,63054.68,63121.72,63214.00,63116.12,63082.00,63186.01,63256.69,63403.34,63420.00,
  63355.51,63343.00,63429.21,63486.53,63518.01,63480.00,63532.44,63537.01,63482.65,63463.18,63520.18,63574.03,
  63583.01,63600.14,63667.99,63584.65,63596.91,63538.50,63514.45,63433.77,63418.22,63377.75,63380.84,63423.29,
  63381.58,63310.11,63323.96,63336.90,63447.99,63639.99,63692.21,63664.50,63660.00,63692.99,63631.10,63662.95,
  63579.57,63569.71,63554.69,63566.01,63499.05,63655.83,63672.36,63699.42,63623.66,63625.04,63902.63,63869.03,
  64044.83,64083.07,64200.00,64078.03,64097.07,64084.00,64115.76,63984.00,64207.27,64224.53,64325.99,64376.55,
  64487.44,64461.56,64428.87,64332.01,64404.00,64368.80,64309.96,64309.19,64416.09,64393.27,64392.73,64373.11,
  64329.18,64338.00,64382.02,64310.00,64295.45,64310.10,64291.25,64365.22,64486.79,64481.82,64532.10,64440.01,
  64457.49,64397.06,64383.71,64347.78,64325.92,64284.00,64200.06,64192.01,64157.69,64128.57,64103.22,64088.67,
  64112.00,64179.99,64185.01,64148.00,64155.73,64216.90,64210.32,64225.01,64254.46,64256.12,64242.76,64230.00,
  64339.11,64430.66,64318.03,64338.82,64280.00,64248.46,64198.97,64156.00,64210.86,64286.81,64296.02,64246.25,
  64164.01,64150.00,64171.95,64153.32,64159.66,64188.19,64202.80,64323.56,64374.03,64385.20,64351.19,64296.62,
  64298.01,64254.01,64230.02,64196.01,64073.72,64192.82,64219.99,64261.76,64995.07,64786.00,64714.16,64743.78,
  64807.43,64820.36,64855.06,64750.00,64704.00,64781.04,64840.00,64798.82,64822.33,64725.40,64670.02,64734.34,
  64799.74,64760.01,64772.00,64719.31,64779.62,64676.00,64643.26,64653.35,64614.10,64611.04,64582.39,64624.38,
  64624.38,64583.37,64604.58,64571.96,64592.13,64637.69,64634.00,64696.25,64722.81,64773.35,64725.42,64582.97,
  64603.79,64563.10,64488.00,64530.00,64487.16,64415.72,64400.48,64405.44,64389.71,64385.51,64351.90,64348.65,
  64361.78,64339.19,64330.71,64314.55,64359.27,64350.00,64316.22,64406.13,64360.60,64316.13,64236.01,64176.59,
  64277.52,64270.00,64339.80,64363.57,64342.58,64364.31,64296.00,64262.00,64288.00,64450.12,64413.95,64391.64,
  64382.99,64365.09,64427.06,64389.96,64397.02,64409.75,64456.71,64506.88,64506.78,64471.20,64515.63,64505.80,
  64493.52,64943.45,64882.15,64920.53,65005.36,65044.01,65012.12,65407.43,65410.89,65456.96,65923.21,66654.00,
  68291.89,68679.98,68554.00,68565.53,68892.66,68589.64,68465.27,68242.39,68005.90,68045.35,68197.29,68193.40,
  68279.63,68431.41,68395.99,68122.01,68181.99,68399.99,68429.44,68683.99,68702.02,68671.35,69048.06,69434.00,
  69639.28,69671.99,69709.46,69304.35,69144.01,69344.93,69258.90,69356.87,69369.06,69317.98,69334.79,69572.72,
  69629.96,69571.98,69420.00,69382.01,69330.00,69634.00,69721.92,69678.00,69510.01,69320.01,69301.27,68986.59,
  68966.07,69190.35,69195.64,69369.58,69359.93,69346.00,69492.01,69471.24,69592.00,69552.56,69406.54,69370.48,
  69600.09,69782.80,69851.99,69804.00,69692.43,69602.56,69816.45,71300.01,71349.73,71508.62,71592.10,71940.52,
  71828.74,72000.01,71789.97,72145.86,72039.99,71809.78,71995.99,71983.99,71898.19,72154.01,71927.07,71792.11,
  71844.76,71686.00,71952.04,72052.85,71964.87,71672.93,71691.99,71822.01,71450.16,71548.00,71826.85,72246.95,
  72413.99,72247.34,72470.83,72308.97,72406.83,72630.89,72837.15,72692.00,72810.00,72762.00,72737.50,72617.78,
  72688.00,72501.42,72431.36,72484.61,72610.00,72719.54,72690.76,72695.87,72830.00,72763.99,72671.75,72701.87,
  72655.45,72742.00,72741.81,72610.00,72792.00,72692.73,72676.22,72927.99,73212.00,73108.01,73025.15,73495.40,
  73716.00,73690.01,73708.02,73990.50,74726.77,74744.04,75129.23,74876.05,74970.92,74725.27,74439.74,74459.31,
  74609.12,74674.56,74510.77,74870.82,74818.07,74958.93,75026.00,75325.98,75200.82,75277.51,75472.73,75289.60,
  75342.01,75394.97,75646.21,75969.99,76410.38,76595.89,76308.65,76892.01,77240.33,77647.34,79258.03,77883.87,
  77711.09,78194.16,77910.71,78048.89,77928.54,77844.21,77810.02,77551.19,77419.01,76836.21,76722.32,76912.29,
  76680.50,77428.01,77223.66,77194.00,77083.93,77308.00,77266.87,76764.01,77067.99,77143.99,77384.68,77703.03,
  77614.36,77503.54,77221.98,76858.57,77383.87,77362.04,77486.01,77561.30,77558.64,77395.48,77392.68,77326.00,
  77388.00,76945.99,77146.00,77145.46,77322.81,77174.00,77028.94,77275.02,77490.00,77474.01,77520.19,77690.01,
  78090.00,78240.71,78505.15,78749.86,78499.84,78514.01,78460.14,78550.00,78409.45,78389.00,78338.03,77909.02,
  77919.99,77832.85,77953.30,78110.70,78016.00,77923.91,77830.01,78058.01,78398.00,78510.26,78470.00,78394.21,
  78768.01,78647.58,78410.98,78397.05,78590.42,78660.90,78470.00,77336.61,77305.15,77175.88,77380.75,77181.07,
  77245.60,77394.60,77486.09,77375.30,77485.44,77418.24,77289.18,77424.28,77226.00,77297.52,77210.55,77376.04,
  77222.35,77203.45,77061.99,76714.41,76934.02,77167.17,76976.00,76863.56,76987.23,77175.01,77130.02,77242.62,
  77330.01,77344.00,77300.27,77225.91,77170.86,77150.00,77288.62,77030.01,77093.21,76960.00,77003.62,76944.77,
  76992.01,77060.01,76978.83,77053.38,77198.00,77395.88,77288.01,77275.02,77084.94,77220.74,77278.01,77240.25,
  77295.99,77227.90,77257.86,77329.77,77281.98,77422.00,77418.25,77412.25,77298.15,77352.18,77311.69,77048.00,
  77183.47,77030.33,76856.01,77101.69,77048.20,77070.01,76997.76,76974.79,76939.99,77022.58,77074.93,77080.01,
  77227.91,77282.47,77302.65,77399.99,77268.09,77253.04,77190.29,77050.02,77114.47,77175.95,77079.46,77083.77,
  76988.01,76849.99,76927.87,77004.30,76961.80,76821.23,76602.00,75889.21,76228.07,76166.88,76053.37,76078.02,
  76226.00,76254.89,76096.95,76299.99,76230.01,76058.72,76007.13,76206.13,76236.35,76519.75,76486.49,76579.18,
  76556.01,76564.50,76549.98,76656.55,76757.53,76856.67,76790.35,76883.38,77170.00,77283.25,77311.02,77080.02,
  77047.83,77238.10,77206.00,77338.87,77438.77,77522.00,77487.62,77552.72,77452.55,77025.14,77186.00,77170.00,
  77199.99,77282.01,77156.13,77277.66,77327.99,77388.00,77429.88,77283.26,77250.00,77245.05,77176.41,77353.94,
  77356.01,77345.51,77341.98,77322.00,77355.24,77443.86,77346.01,77272.00,77387.19,77428.01,77401.60,77697.68,
  78024.18,77622.00,77833.23,77703.56,77668.00,77648.01,77598.88,77470.60,77667.51,77483.99,77734.00,77627.90,
  77432.00,77236.04,77679.50,77439.29,77246.01,77213.99,76922.10,77372.00,77447.93,77453.04,77478.69,77204.92,
  77122.81,76987.01,76933.02,77009.01,77208.45,77098.94,76897.44,77208.60,77055.03,77079.22,77149.40,77396.01,
  77360.91,77351.90,77464.33,77760.00,77593.27,77344.06,77307.15,77248.97,76923.67,77129.97,77041.47,77288.25,
  77418.79,77467.96,77554.08,77846.42,77858.35,77726.31,77617.22,77819.05,77835.23,78568.70,78443.65,78154.00,
  78460.01,78729.26,79159.99,79223.01,79023.99,78288.40,78597.99,79202.01,79391.73,79662.16,79510.92,79548.83,
  79895.88,79298.30,79100.01,79488.00,79668.00,79371.01,79047.60,79103.97,78546.00,78635.96,78761.14,79012.00,
  79013.99,78968.00,78928.35,79030.00,78875.95,78886.00,78758.00,78686.07,78695.56,78904.54,78932.33,79027.19,
  78918.00,78982.00,78984.23,78870.00,78773.99,78772.01,78740.00,78740.44,78904.00,78956.01,78992.75,78963.99,
  78800.09,79372.00,79739.99,79648.00,79823.20,79700.01,79828.00,79867.99,81010.01,80827.01,80649.63,80791.98,
  80636.69,80592.00,80488.01,80496.13,80256.00,80237.25,80363.73,80554.00,80642.00,80708.00,80731.90,80852.19,
  80747.66,80532.34,80574.09,80718.01,80670.01,80513.18,79705.79,79926.08,80198.39,80111.99,79930.77,79844.01,
  79822.00,79748.00,79187.20,79313.99,79274.01,79320.74,79309.63,79100.89,79253.99,79160.74,79117.99,79080.82,
  78884.00,78933.31,78980.00,78812.00,78648.01,78646.01,78647.99,78995.30,79211.88,79167.53,79235.99,79107.28,
  79235.80,79400.54,79502.01,79168.98,79150.00,79228.00,79156.02,78966.00,78798.00,79139.91,79240.01,79317.55,
  79276.01,79172.02,79128.00,79161.49,78933.89,78746.72,78925.95,78881.98,78772.03,78465.99,78206.13,78285.99,
  78466.47,78584.00,78570.00,78932.43,78643.48,78780.01,78889.51,78952.92,78734.93,78591.66,78539.14,78356.00,
  78591.98,78390.63,78631.79,78746.00,78711.95,78872.34,78815.13,78782.00,79230.54,79148.20,79108.00,79046.01,
  79043.51,79060.66,79088.62,79039.50,79009.99,78965.10,78826.00,78902.00,79026.22,79120.10,79085.98,79008.00,
  78898.18,78935.64,78947.92,78987.75,78950.00,78997.46,78925.56,79044.01,78989.68,78998.98,78707.59,78775.30,
  78525.05,78327.12,78444.49,78430.46,78624.13,78722.00,78727.45,78709.31,78629.78,78482.41,78487.26,78400.01,
  78713.71,78265.99,78319.59,78120.67,78052.01,78492.00,78448.66,78456.00,78247.99,77979.87,77790.48,77836.99,
  78159.64,78035.70,78011.65,78077.51,78060.62,77873.99,77991.30,78128.91,78512.05,78514.76,78442.83,78562.52,
  78468.00,78296.62,78472.41,78381.98,78531.97,78436.56,78475.49,78420.00,78396.60,78404.90,78452.04,78794.28,
  78750.00,78714.99,78724.01,78782.98,78821.05,78687.67,78700.00,78708.74,78865.34,79049.99,79023.75,78837.50,
  78902.00,78897.99,78690.01,78667.63,78936.04,78717.98,78898.67,78884.26,78757.21,78736.64,78717.76,78677.34,
  78896.01,78876.50,78830.68,78862.47,78785.06,78813.99,78783.99,78650.01,78662.52,78715.87,78912.55,78677.77,
  78651.85,78750.00,78817.49,78832.42,78795.45,78838.00,79082.17,79635.93,79749.99,79917.32,79755.99,79877.28,
  80493.86,80253.57,79986.00,79932.76,79664.56,79609.10,79626.00,79754.00,79523.99,79438.51,79477.67,79498.01,
  79551.00,79273.63,79282.31,79362.46,79352.62,79236.23,79533.15,79457.22,79911.45,80365.08,80204.05,80677.08,
  80600.00,80491.78,80302.32,80408.00,80412.00,80572.00,80374.00,80623.72,80713.59,80484.00,80442.46,80076.76,
  79912.00,79964.07,80150.69,80163.26,80177.03,80007.60,79910.19,79957.20,79988.02,80020.02,80096.00,80097.55,
  80034.19,80023.99,80184.00,80250.10,80238.71,80284.04,80303.21,80167.03,80321.96,80262.06,80249.58,80216.59,
  80421.58,80418.23,80576.00,80754.45,81130.98,80844.03,80500.38,80235.83,79917.89,80037.99,79926.11,79876.00,
  79910.00,79814.57,79810.49,79844.69,79816.01,79705.26,79643.81,79634.00,79731.50,79806.23,79686.00,79903.26,
  79827.15,79861.98,79904.21,79687.62,79805.27,79578.15,79660.00,79738.52,79788.72,79716.48,79516.78,79382.86,
  79377.34,79277.82,79285.19,79220.48,79303.65,79328.76,79565.89,79694.00,79668.83,79626.03,79604.13,79535.73,
  79526.00,79416.88,79421.05,79371.28,79199.22,79088.00,79330.75,78626.00,78946.08,79416.87,79542.44,79306.13,
  79334.00,78789.09,78331.13,77825.73,77530.50,77800.03,77788.46,78000.00,77940.01,77783.58,77904.00,77744.00,
  77592.00,77408.13,77554.00,77678.18,77705.07,77536.79,77580.03,77562.70,77510.72,77402.01,77407.34,77405.15,
  77412.90,77476.00,77364.00,77448.80,77573.00,77738.72,77758.69,77774.76,77684.41,77696.07,77845.87,77818.24,
  77903.85,77788.72,77733.63,77637.65,77789.49,77828.38,77794.11,77748.01,77629.44,77618.04,77671.18,77680.96,
  77684.45,77622.73,77507.17,77583.76,77602.46,77620.49,77648.91,77701.35,77660.01,77688.35,77632.53,77478.62,
  77409.86,77446.12,77466.82,77466.65,77524.73,77655.14,77626.01,77525.99,77589.75,77580.00,77633.99,77644.00,
  77626.50,77661.84,77650.03,77581.67,77671.51,77688.47,77635.17,77720.00,77700.01,77643.01,77584.67,77596.58,
  77584.00,77575.05,77583.74,77658.54,77659.14,77662.00,77704.32,77686.70,77694.52,77926.01,78014.37,77935.92,
  77903.95,77834.73,77865.36,77987.99,77946.00,78018.00,78027.17,78048.43,77990.77,78020.00,78100.00,78072.89,
  78053.27,78145.99,78158.01,78309.16,78240.90,78252.29,78182.00,78227.99,78182.01,78137.64,78129.92,78154.91,
  78107.61,78098.96,78161.63,78137.37,78146.78,78180.00,78228.34,78241.68,78261.43,78218.49,78230.00,78177.50,
  78216.52,78209.30,78179.86,78072.01,78016.17,78061.66,78081.50,78086.33,78042.50,78102.45,78106.01,78084.93,
  78168.00,78190.43,78144.68,78157.21,78122.04,78021.62,78109.75,78146.01,78140.00,78126.23,78127.71,78123.32,
  78177.41,78245.91,78280.34,78256.01,78230.00,78146.01,78118.00,78148.07,78154.09,78062.00,78074.01,78100.00,
  77991.65,78035.03,78000.01,78017.51,78050.00,78112.50,78145.29,78167.75,78220.00,78190.90,78166.00,78660.00,
  78627.99,78658.01,78785.06,78633.85,78729.90,78790.92,78860.00,78929.01,78868.74,78761.96,78783.71,78665.63,
  78791.68,78859.99,78823.63,79124.00,79043.77,79204.00,79337.93,79178.49,78940.62,79044.82,79021.02,78839.29,
  79009.61,79088.56,79036.69,79035.59,78917.24,78794.00,78856.39,78864.01,78842.00,78475.99,78597.33,78503.59,
  78644.00,78635.87,78653.00,78571.28,78382.11,78460.01,78422.01,78366.16,77678.09,77476.77,77682.00,77754.70,
  77901.33,78032.01,77937.04,77660.16,77775.26,77750.00,77640.94,77952.80,77875.05,77716.42,77473.99,77658.01,
  77731.11,77818.31,77756.71,77590.42,77514.01,77568.00,77622.28,77762.00,77998.84,77974.02,78016.00,78023.13,
  78007.99,78084.00,78093.87,78127.90,78213.01,78270.72,78196.01,78157.60,78094.00,78324.00,78480.80,78652.00,
  78652.06,78699.26,78511.03,78519.99,78438.16,78534.10,78710.01,78623.71,78480.08,78387.85,78315.43,78410.01,
  78092.01,77885.56,77930.39,78086.55,78055.64,78000.00,77867.39,77902.01,78030.08,78517.19,78600.14,78325.59,
  78462.94,78718.00,78580.42,78675.99,78647.20,78726.00,78639.57,78737.22,78534.26,78911.33,78897.36,78956.93,
  78908.00,79188.07,79016.00,79188.08,79090.01,78981.99,78898.06,78960.51,78923.08,78883.68,78864.72,78838.00,
  78960.38,79054.00,78964.32,78894.00,78761.92,78665.36,78593.15,78457.56,78580.57,78559.41,78581.29,78754.74,
  78872.73,78707.98,78652.00,78545.83,78421.38,78575.99,78410.62,78293.99,78215.99,78362.00,78449.99,78430.86,
  78477.87,78792.91,78679.01,78672.60,78829.54,78720.01,78727.11,78858.76,78993.19,79167.51,79179.99,79030.64,
  78897.64,78878.00,78745.39,78724.46,78781.50,78622.71,78632.37,78309.99,77888.00,77979.87,77883.28,77827.28,
  77931.29,78062.24,77915.00,77881.88,78005.85,78136.01,78029.67,77989.14,78009.12,78106.55,78098.97,78031.99,
  77994.01,77970.53,78004.00,77818.91,77888.39,77924.00,78071.99,78269.11,78262.15,78399.99,78167.99,77826.25,
  77869.21,78018.45,77919.06,77668.90,77623.13,77443.01,77596.01,77523.04,77513.92,77520.00,77265.79,77224.15,
  77057.21,76577.01,77153.90,77204.16,77362.45,77309.79,77312.00,77425.99,77400.00,77386.72,77448.45,77114.44,
  77188.68,77146.10,77211.32,77295.35,77072.00,77151.43,77274.02,77262.01,77396.84,77537.50,77439.00,77397.03,
  77262.90,77229.31,77213.25,77351.46,77150.00,76886.93,77020.68,77088.40,77325.48,77226.00,77329.20,77512.00,
  77660.56,77552.00,77563.50,77376.39,77431.27,77589.32,77561.82,77600.02,77744.78,77704.68,77651.07,77581.73,
  77545.93,77614.00,77611.54,77671.00,77598.00,77560.01,77473.85,77417.57,77248.01,76970.87,76854.11,76945.13,
  76891.96,76563.51,76752.26,76640.01,76571.80,76605.99,76680.88,76727.46,76502.00,76646.10,76828.76,76827.99,
  76988.50,76822.56,76613.88,76744.02,76881.11,77381.65,77146.00,77346.83,77336.51,77324.96,77066.42,76819.99,
  77039.92,77369.78,77288.98,77356.01,77464.02,77264.28,77171.50,77128.83,77100.00,77308.90,77381.66,77411.84,
  77447.28,77314.00,77377.76,77391.78,77168.66,77230.12,77341.47,77364.33,77382.36,77369.99,77406.01,77328.00,
  77283.48,77426.69,77284.00,77158.80,77024.53,77124.28,77034.03,77221.82,77195.08,77145.99,77340.01,77171.51,
  77035.87,77109.48,77068.01,77417.64,77438.00,77350.47,77356.70,77488.00,77598.67,77772.25,77816.01,77834.00,
  77750.00,77670.53,77708.00,77644.27,77576.15,77557.55,77776.00,77636.35,77200.01,77486.74,77809.91,77709.85,
  77748.46,77828.67,77835.19,78061.84,77954.01,77900.00,77663.15,77928.00,77979.13,77882.78,77843.34,77874.35,
  77742.67,77724.36,77615.24,77562.89,77630.96,77508.66,77735.88,77822.89,77927.21,77929.91,77948.39,78085.00,
  77970.09,78308.00,78652.38,78548.60,78494.83,78896.01,78840.52,78990.00,79664.01,79764.72,80549.97,80557.84,
  80743.75,80861.20,81348.00,80944.50,80765.96,80801.01,80969.37,81109.50,80997.23,81078.58,81042.00,81259.55,
  80948.00,80979.49,81254.32,81199.99,81546.71,81540.00,81755.41,81412.30,81535.58,81470.01,81473.00,81598.01,
  81762.00,81522.54,81590.00,81378.35,81131.82,81194.93,81140.00,81172.02,81281.99,81234.00,81270.37,81244.00,
  81148.01,81224.00,80972.12,80944.19,80827.07,80785.00,80968.01,80799.50,80716.65,80744.01,80831.99,80931.78,
  80842.01,80873.69,80850.00,80973.99,81267.64,81039.29,81070.54,80980.01,81024.32,80985.99,80996.15,81018.28,
  80725.38,80847.84,80797.39,80938.02,80862.05,80769.91,80656.87,80773.96,80982.57,81048.29,81147.16,81091.16,
  81037.65,81169.09,81056.63,80963.99,80961.18,81069.83,81179.63,81187.15,81336.21,81247.99,81224.86,81250.38,
  81340.00,79686.00,79453.96,79233.99,79312.00,79401.99,79378.67,79414.01,79378.58,79036.05,78915.71,79198.84,
  79413.03,79520.97,79429.33,79454.00,79549.34,79852.96,79745.73,79616.00,79511.59,79479.45,79472.22,79527.54,
  79534.55,79638.01,79618.15,79706.00,79808.23,79682.72,79793.34,79815.59,79759.46,79724.01,79697.04,79769.59,
  79772.57,79762.26,79624.00,79692.56,79706.00,79662.01,79636.09,79611.11,79736.03,79668.01,79660.77,79672.68,
  79652.71,79627.21,79573.36,79626.03,79693.99,79635.74,79533.34,79564.00,79521.56,79619.45,79569.09,79545.75,
  79584.00,79622.75,79582.00,79539.99,79558.28,79533.28,79500.01,79558.73,79586.04,79522.01,79577.53,79626.54,
  79643.03,79664.00,79644.01,79692.44,79717.58,79730.74,79709.96,79662.01,79639.43,79615.30,79650.00,79719.41,
  79697.72,79689.48,79631.28,79622.00,79615.99,79600.01,79618.01,79649.50,79623.95,79608.00,79609.28,79662.46,
  79654.97,79726.91,79704.14,79721.96,79754.06,79654.31,79613.67,79664.76,79730.03,79707.30,79719.76,79724.01,
  79693.36,79751.23,79806.01,79784.11,79891.99,79936.74,80042.00,80131.99,80029.29,80043.33,80058.60,80001.99,
  79954.71,79965.99,79999.98,79940.01,79962.93,79855.36,79754.00,79737.99,79719.99,79778.91,79737.83,79788.00,
  79858.13,79918.01,79906.02,79930.00,79811.99,79769.99,79783.99,79755.00,79803.94,79820.68,79831.75,79910.00,
  79927.37,79880.01,79868.00,79962.01,79922.00,79981.37,79951.39,79997.86,79911.46,79878.05,79907.28,79937.08,
  79899.13,80107.99,80028.01,79971.13,79932.00,79913.00,79866.01,79804.00,79845.00,80020.00,79989.13,79925.12,
  79834.46,79824.25,79784.65,79678.51,79823.23,79846.00,79805.00,79873.50,79804.00,79779.74,79837.17,79927.74,
  79967.93,79856.05,79885.77,79921.87,79973.57,80013.02,80003.93,79979.33,79902.77,79953.92,79919.17,79930.00,
  79972.04,79938.01,79922.04,79886.00,79794.07,79794.23,79829.98,79750.00,79671.82,79718.18,79543.06,79538.51,
  79635.92,79692.01,79716.50,79698.00,79712.85,79720.24,79682.00,79626.00,79696.42,79748.22,79745.34,79835.97,
  79916.45,79953.06,79955.34,79867.66,79850.63,79807.92,79829.99,79809.56,79934.01,79953.99,79912.00,80003.70,
  79907.72,79910.60,79944.38,79753.25,79824.00,79972.98,80055.17,80191.67,80122.00,80383.25,80341.83,80328.00,
  80199.89,80150.01,80160.01,79958.55,79918.56,79854.46,79926.14,79837.03,80032.01,80264.00,79874.24,79792.78,
  79729.42,79631.88,79596.39,79683.95,79605.15,79680.85,79724.00,79778.91,79855.99,79865.10,79759.47,79812.77,
  79717.44,79680.00,79659.27,79618.82,79424.32,79284.00,79397.83,79466.34,79466.13,79480.62,79437.38,79528.39,
  79480.00,79392.27,79313.85,79377.32,79421.75,79447.98,79360.00,79411.99,79445.71,79414.02,79420.16,79425.61,
  79530.00,79472.82,79606.84,79623.99,79643.21,79374.99,79352.01,79176.33,79053.80,79030.17,79191.95,79048.00,
  79027.84,78776.42,78821.99,78911.99,78832.00,78999.01,79028.87,79152.00,79121.43,79153.02,79185.73,79174.96,
  79141.91,79158.90,79196.16,79165.98,79243.43,79342.39,79365.82,79236.76,79213.97,79188.42,79238.00,79266.00,
  79232.01,79192.72,79164.00,79154.47,79104.00,78812.96,78952.19,79132.01,79013.00,79119.99,79112.01,79053.78,
  79004.00,79218.00,79313.08,79298.00,79397.99,79319.66,79441.99,79339.24,79265.61,79134.01,78930.01,78921.17,
  78773.36,78949.23,78906.28,78812.11,78815.02,78781.98,78678.71,78708.00,78825.88,78626.01,78578.00,78589.99,
  78387.63,78426.37,78323.59,78410.00,78468.08,78434.31,78482.00,78389.16,78476.89,78530.71,78418.00,78490.01,
  78476.65,78761.99,78761.99,78741.98,78847.93,78670.10,78568.00,78313.89,78443.02,78440.26,78430.01,78222.01,
  78377.84,78333.99,78449.99,78472.97,78335.09,77844.27,77961.66,78151.64,78337.46,78407.73,78567.52,78644.96,
  78465.00,78721.54,78904.00,78648.82,78633.98,78796.00,78735.89,78709.94,78594.96,78535.60,78504.38,78676.01,
  78731.99,78608.21,78436.00,78468.00,78474.00,78420.50,78446.00,78610.00,78583.18,78526.01,78487.99,78555.77,
  78542.36,78523.97,78492.18,78505.99,78504.56,78490.00,78562.44,78498.01,78460.00,78448.12,78455.80,78719.22,
  78630.00,78698.13,78774.65,78740.01,78734.01,78839.99,78891.50,78802.45,78821.99,78792.00,78726.01,78592.45,
  78577.71,78650.01,78638.01,78841.62,78896.01,79195.07,79171.50,79273.85,79131.18,78926.67,78923.43,79121.65,
  79156.19,79187.41,79159.03,79249.36,79277.42,79196.25,79277.43,79411.46,79683.38,79640.00,79698.02,79534.36,
  79430.53,79082.87,78952.01,79004.13,79082.01,79071.45,78920.01,78869.61,78995.98,79024.44,79324.75,79390.00,
  79405.25,79528.58,79606.14,79523.45,79620.05,79246.68,79140.69,79086.01,79274.74,79000.00,78958.01,78478.01,
  78377.23,78643.39,78596.70,78666.96,78634.01,78806.02,78804.90,78871.62,78854.17,78702.49,78776.01,78600.00,
  78624.00,78534.01,78414.42,78484.07,78534.00,78296.82,78234.94,78254.67,78107.48,78277.61,78324.07,78241.61,
  78282.53,78244.39,78145.02,77859.73,78031.46,78031.97,77924.06,78157.56,78184.00,78230.00,78306.43,78269.28,
  78325.31,78159.97,78180.70,78334.80,78176.00,78174.92,78094.00,78040.01,78024.01,78262.19,78357.86,78382.07,
  78395.74,78368.68,78328.08,78344.86,78387.63,78339.99,78400.00,78477.50,78476.60,78418.85,78536.71,78308.92,
  78216.65,78198.00,78416.01,78214.01,78025.38,78021.14,78112.00,78080.70,78170.73,78100.53,78110.00,78150.01,
  78206.02,77962.63,77992.01,77985.10,77979.86,77986.78,77863.21,77908.56,78004.01,78006.00,77840.80,77823.75,
  77796.93,77130.25,76896.01,76835.33,76934.00,76936.22,77174.44,77085.90,77276.01,77282.01,77412.01,77336.01,
  77108.01,77216.01,77250.00,76986.00,76932.00,77044.88,77200.01,77180.01,77321.54,77361.93,77328.72,77020.01,
  77074.00,77158.01,77252.00,77172.01,77190.01,77254.00,77160.83,77323.82,77277.80,77298.01,77268.08,77258.01,
  77230.69,77158.01,77144.00,77144.01,77070.01,76862.99,76836.45,76516.23,76734.29,76776.71,76568.72,76818.09,
  76848.85,76762.37,76908.59,76901.29,76813.09,76891.61,76971.43,76990.00,76809.51,76868.39,76838.68,76883.03,
  76824.33,76874.17,76891.80,76982.31,77183.41,77096.01,77114.01,77143.60,77101.31,77188.47,77252.86,77410.01,
  77276.01,77238.70,77298.01,77323.37,77336.01,77263.82,77230.70,77182.00,77384.92,77424.00,77364.93,77284.01,
  77150.01,76964.22,77042.00,77082.01,77041.73,77017.38,76993.25,76786.00,76850.65,76906.14,77036.12,76924.46,
  77095.12,77590.01,78032.99,77726.00,77526.01,77877.29,79242.56,79065.47,79048.00,78652.01,78798.51,78512.23,
  78720.76,78652.01,77732.25,77799.90,77668.61,77798.01,77916.00,77753.01,77836.00,77610.01,77534.00,77088.01,
  77212.00,77118.00,77054.00,77217.56,77235.76,77306.65,77286.01,77458.90,77384.00,77408.00,77339.33,77362.68,
  77361.18,77340.01,77108.01,77184.00,77120.47,77118.11,77150.00,77119.69,77190.00,77184.01,77225.70,77304.07,
  77279.91,77288.76,77287.43,77365.88,77329.08,77277.03,77272.37,77306.01,77286.09,77234.72,77288.00,77281.03,
  77287.69,77246.01,77268.09,77294.00,77252.01,77251.50,77222.75,77233.78,77202.01,77240.00,77218.00,77209.94,
  77239.00,77316.41,77289.73,77342.54,77311.10,77286.48,77269.55,77296.01,77303.53,77350.83,77360.01,77366.01,
  77383.69,77339.99,77349.44,77398.00,77380.10,77374.00,77332.94,77327.51,77292.27,77342.19,77356.04,77330.00,
  77328.01,77319.98,77340.00,77309.99,77318.76,77296.04,77366.52,77368.94,77420.83,77454.01,77461.24,77435.00,
  77453.21,77403.30,77380.37,77361.99,77378.01,77355.96,77358.01,77353.25,77288.07,77232.22,77210.58,77168.90,
  77195.99,77179.99,77131.00,77178.14,77121.79,77070.00,77114.99,77181.95,77194.00,77180.01,77170.00,77165.52,
  77206.01,77244.86,77264.01,77262.01,77202.01,77193.07,77232.17,77272.61,77251.65,77246.01,77278.73,77274.19,
  77270.31,77210.65,77276.02,77272.84,77254.50,77292.01,77319.97,77280.01,77260.00,77308.00,77289.96,77277.38,
  77257.19,77213.47,77192.01,77202.01,77216.99,77214.01,77210.01,77246.01,77281.99,77310.01,77322.01,77310.00,
  77296.43,77306.01,77122.35,77170.73,77142.04,77162.51,77127.99,77066.19,77026.63,76821.68,76813.71,76824.42,
  76650.00,76720.01,76808.01,76792.32,76755.19,76690.36,76677.29,76533.29,76665.76,76776.00,76792.32,76802.00,
  76834.01,76738.80,76763.33,76768.82,76584.67,76770.40,76853.02,77009.52,77110.01,77186.01,77216.01,77117.71,
  77038.01,77171.53,77134.83,77206.00,77244.01,77314.00,77276.14,77370.17,77302.02,77274.01,77328.94,77365.50,
  77332.55,77369.03,77338.87,77284.01,77269.49,77245.66,77284.00,77300.00,77326.01,77326.01,77348.01,77362.81,
  77420.41,77385.49,77316.00,76934.00,76836.00,76740.00,76714.00,76728.00,76743.83,76828.57,76842.01,76906.00,
  76472.96,76801.11,76808.00,76758.00,76854.01,76822.00,77118.97,77381.48,77533.99,77496.74,77600.00,77791.12,
  77817.76,77541.38,77596.33,77588.47,77636.15,77634.68,77681.78,77644.76,77514.18,77558.40,77611.79,77778.27,
  77569.90,77742.99,77593.15,77667.63,77711.88,77858.35,77892.24,77774.10,77760.00,77752.00,77728.80,77708.01,
  77778.00,77892.01,78141.57,78039.79,77971.16,77954.32,77906.60,77761.80,77910.75,77824.99,77776.00,77831.35,
  77999.99,77918.01,77698.01,77714.01,77860.30,78150.01,78168.01,78512.00,78398.01,78424.31,78521.06,78502.01,
  78407.67,78559.25,78578.02,78433.76,78662.18,78638.00,78769.42,78828.01,78887.16,78845.36,78937.98,78848.19,
  79135.72,79181.83,79226.01,79072.09,79143.03,79136.00,78982.00,79184.00,79438.00,79334.84,79100.00,78890.96,
  78907.23,78817.47,78757.83,78827.34,78590.00,78655.10,78557.98,78425.80,78394.65,78311.18,78189.21,78121.25,
  78017.99,77965.63,77952.93,77828.10,77856.46,78017.52,77917.86,77986.34,77956.59,77878.50,77913.72,77720.01,
  77842.88,77801.75,77676.99,77642.39,77624.21,77646.65,77567.12,77409.46,77465.99,77462.00,77630.00,77573.56,
  77410.16,77442.76,77286.70,77218.00,77279.55,77034.28,76930.01,76810.01,76856.01,76844.00,77000.01,76933.35,
  76912.00,76991.62,76984.05,76996.25,76892.00,77052.01,77053.80,77038.51,77001.08,76926.33,76940.01,76922.60,
  76953.81,76947.51,76957.65,76987.35,76952.00,76422.56,76618.77,76406.35,76347.23,75912.01,75942.01,76023.25,
  76348.01,76439.42,76512.00,76282.02,76482.38,76368.00,76388.00,76273.85,76522.01,76772.00,76962.00,76878.01,
  76919.08,75773.02,76000.00,75978.93,75919.82,75897.53,76186.48,76042.00,75744.94,75862.19,75935.24,75874.76,
  75680.51,75748.77,75453.85,75381.89,75493.00,75613.72,75668.00,75896.99,75734.22,75673.74,75644.48,75702.64,
  75850.07,75802.27,75772.10,75786.07,75871.46,75659.55,75489.14,75659.07,75940.50,75964.78,75886.35,75956.98,
  75856.77,75792.02,75824.01,75889.99,75870.10,75929.02,75864.02,75802.01,75884.18,75966.12,75962.01,75996.02,
  75916.81,75932.01,76030.01,75880.02,75817.86,75819.67,75766.63,75523.47,75436.78,75558.41,75736.01,75796.23,
  75834.58,75919.01,75993.00,75944.35,75972.01,75987.79,75990.20,75916.00,75978.01,76236.00,76250.00,76115.98,
  75934.80,75961.45,75967.99,75799.46,75770.29,75776.16,75646.01,75570.66,75828.00,75762.01,75697.82,75762.01,
  75638.53,75730.01,75788.41,75842.00,75788.00,75688.01,75768.00,75727.06,75715.36,75460.65,75768.01,75798.01,
  76015.09,75978.36,75632.00,75949.61,75550.98,75976.41,76080.00,76219.99,76216.01,76130.01,76178.34,76116.01,
  76074.56,75960.13,75976.00,75892.00,75758.21,75816.01,75675.88,75845.32,76076.49,76207.72,76206.01,76328.00,
  76404.96,76434.00,76342.77,76301.82,76631.36,76607.89,76374.21,76220.00,76179.23,76426.01,76370.01,76440.00,
  76500.00,76482.01,76441.99,76320.14,76214.26,76370.10,76539.81,76477.36,76491.27,76359.19,76333.88,76464.95,
  76448.00,76561.32,76477.45,76536.01,76522.93,76512.61,76462.76,76418.01,76462.00,76494.00,76574.63,76689.51,
  76689.05,76597.04,76468.05,76398.00,76350.00,76325.01,76402.01,76434.35,76394.33,76192.00,76482.00,76820.00,
  76996.77,76870.18,76736.59,76659.30,76472.01,76152.00,76694.07,76965.72,76943.57,76620.54,76502.46,76350.26,
  76464.01,76766.28,76780.01,76731.47,76710.79,76706.01,76753.46,76820.01,76924.97,76716.00,76667.86,76719.99,
  76744.39,76626.82,76575.96,76564.62,76581.17,76603.59,76594.01,76636.00,76711.46,76527.45,76556.01,76506.87,
  76560.04,76525.01,76415.85,76367.21,76273.69,76418.01,76420.00,76494.50,76490.00,76436.09,76417.01,76472.35,
  76374.00,76431.35,76590.00,76550.00,76588.01,76696.59,76744.01,76770.00,76931.65,76946.63,76988.30,77322.99,
  77426.90,77343.05,77383.47,77291.22,77276.61,77450.63,77575.97,77528.20,77600.72,77590.64,77493.80,77496.00,
  77544.01,77526.01,77604.00,77627.36,77798.01,77822.01,77798.01,77767.10,77960.01,77968.73,78272.15,78377.30,
  78162.96,78054.00,78212.01,78196.59,78280.93,78230.01,78285.34,78118.01,78053.43,78026.01,78062.00,78083.43,
  78023.29,78120.00,78043.11,78029.00,78178.00,79297.04,80073.09,80303.26,80705.08,80784.67,80937.83,80768.43,
  80965.99,80644.80,80725.60,80967.33,81051.56,80999.99,80846.74,80898.95,80745.20,80774.00,81019.00,80872.00,
  80990.25,80943.39,80938.43,81196.00,81257.43,81244.68,81204.76,81078.01,81022.00,81168.01,81110.01,81277.61,
  81190.01,81220.69,81238.20,81241.98,81265.00,81124.00,81139.02,81175.64,80999.14,80899.99,80883.87,80976.01,
  81100.00,81322.03,81668.98,81281.07,81260.97,81172.00,81280.99,81375.93,81355.00,81322.01,81304.72,81288.00,
  81142.20,81168.01,81136.01,81208.30,81137.69,80971.95,81024.00,81044.32,81073.32,81026.62,81040.01,81001.51,
  80966.54,81069.85,81052.01,81164.00,81103.20,81054.01,81100.16,81242.00,81298.00,81322.01,81312.01,81435.11,
  81410.00,81262.77,81325.77,81308.00,81306.86,81258.00,81216.70,81313.50,81272.00,81286.01,81302.63,81347.99,
  81223.24,81280.04,81330.00,81238.54,81233.10,81263.09,81364.01,81383.62,81574.21,81536.78,81586.01,81700.00,
  81569.41,81919.05,81636.01,81760.21,81825.97,81861.08,81839.49,81716.00,81538.01,81498.02,81464.01,81382.74,
  81443.93,81489.99,81428.07,81380.86,81397.69,81327.69,81354.01,81412.93,81249.04,81287.10,81155.33,81000.00,
  81060.00,81020.00,81100.41,81006.01,81062.82,81246.01,81261.35,81281.02,81306.00,81279.67,81249.99,81285.99,
  81318.01,81330.00,81293.37,81138.50,81122.00,81078.01,81097.99,81152.03,80984.49,80562.86,80331.52,80247.39,
  80382.66,80387.99,80486.38,80429.60,80426.42,80383.95,80432.40,80600.00,80554.48,80540.00,80494.31,80520.00,
  80465.12,80379.06,80309.44,80344.01,80397.58,80340.01,80311.61,80420.09,80378.94,80256.00,80264.85,80267.89,
  80382.01,80552.00,80470.01,80411.10,80380.01,80357.67,80319.58,80366.18,80372.45,80458.96,80493.20,80488.01,
  80368.19,80356.01,80493.76,80574.49,80502.38,80562.98,80564.57,80592.01,80529.89,80633.33,80682.01,80766.00,
  80667.20,80839.50,80912.00,81160.08,81182.64,81376.01,81334.01,81240.01,81161.31,81392.00,81147.94,81104.01,
  81271.20,81218.05,81036.00,81090.01,81116.64,81230.01,81177.32,81154.01,81187.34,81139.73,81091.85,80769.55,
  80882.00,80804.32,80932.01,81295.11,81162.00,81112.83,81222.85,81157.52,81163.03,81262.01,81178.00,81683.96,
  81738.75,81693.92,81607.72,81794.00,81584.00,81468.06,80996.97,81368.01,81430.00,81257.02,81310.61,81324.00,
  81444.97,81470.01,81425.23,81282.56,81304.94,81419.39,81400.01,81326.01,81582.02,81628.00,81550.00,81668.73,
  81814.01,81400.01,81639.90,81561.46,81614.01,81503.75,81720.01,81894.00,82240.00,83531.23,83760.00,83925.54,
  84457.18,85030.40,84653.71,84565.25,84368.16,84262.44,84441.77,84600.01,84674.01,84828.84,84887.19,85000.49,
  85084.49,85290.37,85323.00,85169.14,84946.89,85080.58,85466.34,85321.82,85722.72,85799.00,85844.14,86289.14,
  85849.99,86119.99,85927.71,85727.30,85846.89,85857.20,85961.91,85950.14,85884.93,85893.89,85897.21,85987.64,
  85923.02,85923.13,86051.75,86055.65,86372.66,86577.63,86490.11,86750.40,87278.42,86949.00,87001.68,86594.76,
  86625.94,86790.35,86588.29,86622.02,86418.95,86428.29,86453.74,86649.18,86500.00,86462.01,86620.00,86478.16,
  86406.97,86357.77,85890.71,85786.21,85772.81,85681.72,85616.23,85605.08,85744.00,85812.52,85714.90,85544.03,
  85612.00,85486.84,85692.83,85624.00,85565.99,85526.01,85452.00,85404.72,85215.06,85424.01,85397.37,85349.01,
  85372.00,85494.73,85384.01,85443.16,85322.71,85247.10,85344.00,85488.00,85419.69,86149.66,86223.77,85934.01,
  85900.42,86043.87,86253.99,86044.00,85866.02,85846.00,85904.00,85980.78,85924.31,86106.18,85986.62,85918.01,
  86104.01,85982.01,86024.01,86062.59,85743.06,85938.22,86346.01,86350.01,85930.86,85900.96,86258.01,86314.00,
  86284.52,86560.01,86413.12,86184.00,86090.12,86232.00,86421.13,86430.00,86584.76,86477.77,86570.24,86525.23,
  86289.88,86402.81,86461.44,86477.22,86531.87,86376.02,86192.44,86207.99,86329.33,86322.01,86264.01,86253.78,
  86248.80,86208.95,86184.01,86038.01,86164.01,86216.00,86124.01,86383.94,86226.01,86132.01,86208.56,86349.62,
  86450.00,86444.01,86457.30,86721.43,86632.68,86277.85,86370.00,86378.01,86589.00,86488.00,86552.26,86546.57,
  86691.93,86887.99,86704.27,86842.00,87020.02,87142.43,87166.95,86930.26,86781.65,86740.63,86496.01,86606.01,
  86424.00,86562.61,86469.66,86358.70,86406.04,86057.27,86124.77,86179.52,86151.37,86088.01,85899.99,85945.31,
  85888.43,85800.01,85854.33,85859.25,85800.01,85876.00,85923.07,85742.47,85506.01,85509.99,85649.95,85472.63,
  85485.41,85463.04,85510.91,85372.00,85548.00,85835.08,85792.01,84875.88,84041.66,84312.51,84533.99,84652.63,
  84505.46,84296.89,83996.01,84345.88,84239.38,84091.13,84038.00,83810.47,84064.49,84259.24,84326.56,84203.35,
  84158.01,84230.23,84330.00,84370.90,84410.00,84448.00,84518.00,84340.00,84303.33,84401.19,84232.86,84370.73,
  84418.00,84499.29,84419.48,84594.00,84484.01,84496.00,84563.01,84492.08,84483.95,84464.00,84397.60,84358.00,
  84338.00,84364.00,84318.00,84281.96,84230.00,84138.08,84104.35,83946.56,84164.19,84332.01,84365.54,84333.55,
  84056.00,84010.01,83934.01,83822.00,83934.54,83875.41,84046.00,84200.00,84183.00,84194.00,83978.02,84118.01,
  84193.98,84190.01,84113.99,84089.38,84411.55,84430.17,84524.02,84401.99,83778.01,83738.00,83660.00,83460.72,
  83364.00,83170.52,83263.95,83302.00,83264.01,83397.34,83512.20,83572.01,83522.00,83455.32,83494.58,83533.16,
  83550.01,83500.01,83604.26,83755.87,83780.00,83942.00,84258.43,84230.00,84875.22,84413.67,83673.77,83901.07,
  84125.71,84428.00,84418.00,84262.01,84706.72,84555.65,84500.33,84478.00,84329.71,84172.01,84110.00,84258.00,
  84424.01,84423.84,84476.01,84583.99,84643.87,84451.24,84412.65,84250.00,84266.00,84387.33,84371.63,84340.00,
  84426.84,84488.92,84350.00,84333.97,84129.52,84150.01,84277.32,84306.72,84435.26,84412.08,84410.24,84657.87,
  84673.41,84598.86,84590.01,84700.03,84540.16,84479.69,84610.73,84841.53,84692.01,84485.06,84226.16,84253.93,
  84146.01,84213.20,84231.19,84072.01,84119.99,84278.00,84208.01,84168.45,84190.02,84256.23,84194.01,84120.00,
  84102.99,84031.56,84036.00,83820.79,84046.00,83915.18,84043.96,84121.75,84432.00,84322.49,84417.06,84596.82,
  84814.01,84630.70,84570.01,84496.01,84728.56,84784.00,84713.66,85221.94,84926.99,84716.69,84582.64,84368.41,
  84405.90,84435.99,84471.80,84460.00,84104.22,84010.00,83923.71,83580.01,83649.76,83684.46,84016.01,84001.90,
  83766.46,83474.35,83796.01,84010.48,83972.01,83906.01,83742.22,83959.93,83694.84,83803.70,83785.11,83998.76,
  83958.00,83980.54,83968.00,84049.97,84007.30,83986.47,84020.01,83974.49,84064.92,84122.01,83886.00,83696.49,
  83773.68,83814.60,83792.00,83933.94,83906.00,84079.69,84083.05,84059.94,84097.04,84080.00,84099.99,84074.05,
  83950.41,83881.40,83910.01,83933.73,83944.79,84041.37,84076.66,84136.01,84029.77,84010.00,84010.00,83944.01,
  84027.09,83951.28,83939.00,83985.68,83894.43,83983.24,83976.00,83967.97,83931.50,83960.01,83919.69,83893.18,
  83936.00,83913.00,83891.22,84010.32,84014.03,84038.01,84116.80,84080.08,84100.77,84293.10,84220.01,84018.89,
  84031.18,84018.99,84021.95,84113.29,84143.55,84148.00,84179.92,84171.85,84163.35,84176.05,84176.00,84150.00,
  84103.66,84050.01,84051.90,84008.01,83932.00,83932.26,83939.10,83960.01,83980.00,84021.70,84020.00,84020.02,
  84058.49,84134.77,84155.99,84135.75,84112.22,84152.32,84120.00,84087.98,84070.75,84101.72,84132.40,84100.61,
  84069.27,84006.06,83998.68,84022.95,84039.03,84016.78,84016.63,84018.01,84082.84,83890.01,84030.34,84118.06,
  84220.97,84163.99,84158.75,84345.26,84364.00,84275.11,84276.01,84356.91,84384.73,84349.79,84433.10,84328.37,
  84266.01,84350.50,84306.01,84391.99,84333.00,84400.99,84495.01,84498.01,84516.01,84479.84,84450.00,84488.81,
  84387.59,84403.71,84402.15,84490.00,84426.00,84315.38,84329.60,84391.54,84398.86,84548.00,84478.06,84605.94,
  84599.21,84528.54,84511.69,84540.77,84534.60,84626.01,84791.00,84816.39,84810.01,84749.00,84800.00,84658.00,
  84700.59,84804.24,84944.01,85032.41,84930.00,84858.01,84883.00,84910.02,84905.55,84912.34,84898.00,85002.83,
  84970.11,84996.00,84802.01,84649.99,84945.01,84798.93,85030.41,84996.74,84708.00,84734.01,84538.02,84514.32,
  84624.00,84436.23,84463.37,84563.99,84578.01,84392.01,84426.00,84390.00,84444.00,84476.79,84574.00,84604.44,
  84740.01,84758.01,84818.87,84795.96,84702.01,84771.40,84736.01,84812.99,84621.75,84639.98,84552.00,84682.01,
  84607.51,84548.72,84688.07,84329.32,84555.65,84184.36,84195.27,84224.00,84408.00,84340.63,84472.00,84430.01,
  84792.47,84300.01,84140.00,83959.63,84078.00,83815.43,83694.43,83745.42,83627.27,83493.10,83418.24,83438.01,
  83330.01,83445.02,83338.60,83430.53,83484.57,83500.01,83490.21,83335.38,83066.98,83140.66,83184.01,83247.35,
  83062.00,83186.95,83164.78,83086.00,82942.01,82944.71,82966.01,83040.06,82844.01,82922.00,82962.00,82879.11,
  82818.01,82626.01,82666.01,82762.04,82816.93,82950.00,82960.00,82994.01,83021.05,83069.98,83082.54,83383.90,
  83369.70,83340.91,83579.75,83406.20,83567.47,83741.62,83641.99,83401.65,83244.00,82948.33,83020.00,82956.86,
  83068.00,83211.33,83370.00,83420.93,84012.01,83724.00,83723.10,84249.99,83905.01,84014.99,83880.33,83972.15,
  83938.36,83869.49,84041.19,83727.59,83638.00,83320.53,83389.54,83570.53,83492.00,83500.01,83548.00,83586.00,
  83468.31,83427.64,83218.01,83181.98,83236.00,83488.64,83544.01,83455.00,83590.00,83602.85,83500.01,83525.65,
  83549.04,83532.00,83185.69,83035.72,82827.73,82968.55,83068.00,83020.10,82975.59,83034.30,82967.40,82895.43,
  83210.01,83123.14,83069.99,83128.02,83226.00,83163.83,83212.98,83260.00,83316.01,83298.01,83431.02,83892.89,
  83881.93,83899.91,84007.06,83987.40,83996.22,84017.64,83980.97,84044.75,84166.93,83856.01,83874.01,83782.00,
  83849.55,84000.00,84258.01,84208.52,84150.00,84018.01,84030.49,84030.19,84068.30,84262.50,84358.01,84327.44,
  84203.93,84353.78,84332.85,84410.01,84361.84,84192.01,84200.01,83925.30,83942.16,83890.85,83752.01,83430.82,
  82994.54,83179.58,83068.00,83030.00,83258.00,83044.01,83061.27,83166.47,83178.00,83132.01,83078.01,83428.01,
  83427.65,83632.01,83640.00,83599.89,83547.99,83436.00,83594.01,83537.74,83630.25,83641.94,83616.39,83558.83,
  83422.01,83506.43,83503.99,83658.41,83598.01,83606.02,83612.01,83845.93,83759.03,83660.00,83663.66,83529.04,
  83578.01,83490.09,83453.36,83427.40,83429.19,83434.01,83448.01,83486.01,83420.01,83386.47,83384.68,83332.00,
  83321.39,83362.00,83300.65,83369.08,83370.01,83316.38,83210.01,83234.01,83383.97,83472.80,83384.00,83128.01,
  83160.04,83106.00,83043.14,83016.03,83308.01,83425.67,83304.92,83130.01,83133.99,83080.01,83062.41,83291.94,
  83426.95,83574.40,83632.01,83706.53,83787.92,83888.58,83918.01,83844.99,83858.00,83934.01,83915.16,83883.94,
  83939.61,84828.16,85290.32,85394.57,85188.00,84515.45,84637.74,84354.01,83768.38,83553.98,83800.01,83952.98,
  83895.48,84114.01,84134.43,84361.98,84294.00,84356.01,84349.44,84298.01,84217.37,84008.00,84031.46,84006.00,
  83919.81,83854.46,83950.00,83760.00,83749.24,83824.02,83603.16,83655.74,83725.99,83689.40,83673.99,83766.01,
  83726.00,83708.25,83757.72,83728.69,83824.01,83810.16,83685.85,83700.63,83662.01,83621.60,83623.60,83509.05,
  83488.01,83570.72,83509.03,83590.00,83635.01,83600.53,83518.07,83600.01,83541.31,83447.75,83490.78,83474.01,
  83529.33,83714.20,83754.01,83934.91,83860.01,83930.88,84110.01,84246.01,84288.20,84212.01,84291.48,84376.01,
  84347.35,84160.89,84121.45,84055.62,83364.29,83544.14,83429.93,83392.95,83431.30,83491.18,83566.97,83690.38,
  83761.88,83887.25,83782.01,83703.56,83686.65,83884.73,83966.28,83866.65,83874.01,83956.22,83905.76,83992.69,
  83912.01,83902.00,83736.02,83523.41,83476.04,83940.01,83939.67,83800.00,84120.00,84020.01,84050.65,84092.80,
  84094.26,83889.44,84162.65,84317.29,84305.49,84329.81,84202.01,84432.89,84919.19,85054.99,84908.01,84881.46,
  84802.95,84972.00,84802.02,84800.19,84612.01,84648.48,84675.36,84786.01,84766.65,84609.99,84634.00,84619.56,
  84591.35,84494.07,84544.99,84748.60,84702.34,84678.18,84749.73,84668.13,84729.98,84838.01,84880.05,84888.53,
  84802.02,84824.15,84784.89,84667.64,84614.01,84578.01,84910.00,85086.02,84934.01,84988.01,85188.00,85306.00,
  85280.93,85425.87,85512.90,85463.58,86788.12,86525.32,86652.12,86576.00,86346.52,86137.34,86002.01,85902.73,
  86025.96,86002.01,85992.95,85956.67,85956.01,85768.82,86089.65,86320.01,86400.00,86323.84,86236.00,86194.03,
  86209.07,86338.14,86364.02,86336.01,86409.39,86428.01,86297.60,86458.01,86431.33,86497.53,86424.85,86406.03,
  86616.35,86476.00,86810.00,86692.00,86606.58,86900.31,86565.05,86356.00,86081.86,85954.00,85686.93,85639.20,
  85484.01,85341.49,85326.00,85208.01,85178.70,85192.00,85160.01,84919.91,84584.74,84604.22,84774.75,84891.22,
  84621.24,84040.72,84262.01,84129.76,84141.01,84186.01,84315.28,84374.01,84348.00,84238.01,84459.04,84496.00,
  84434.01,84520.00,84531.69,84545.91,84525.01,84510.00,84560.00,84490.72,84566.00,84579.39,84518.01,84519.32,
  84558.69,84630.90,84660.11,84651.80,84614.59,84627.16,84640.00,84614.00,84641.51,84679.04,84600.00,84532.64,
  84594.01,84655.40,84699.56,84663.64,84528.00,84550.01,84577.23,84570.19,84619.63,84637.43,84652.09,84628.37,
  84649.55,84652.82,84586.00,84587.99,84629.65,84570.01,84560.00,84643.46,84589.87,84625.63,84616.01,84640.01,
  84598.06,84590.06,84600.01,84580.76,84586.23,84601.00,84636.13,84645.00,84651.22,84659.46,84672.01,84695.99,
  84861.40,84822.01,84888.02,84853.32,84812.01,84833.43,84870.04,84792.42,84826.00,84752.00,84856.01,84873.10,
  84838.66,84820.25,84867.28,84840.16,84813.22,84844.04,84868.03,84889.74,84894.01,84988.48,85012.00,84989.25,
  84995.78,84942.01,84949.99,84869.85,84828.11,84784.99,84842.50,84887.68,84889.15,84858.46,84749.75,84685.04,
  84710.68,84701.45,84715.15,84787.56,84784.01,84802.00,84776.01,84760.01,84738.01,84778.35,84753.56,84820.03,
  84808.93,84804.06,84790.00,84770.00,84747.50,84774.86,84802.59,84828.01,84836.01,84800.01,84802.17,84812.36,
  84796.41,84884.97,84840.87,84808.12,84812.01,84812.00,84811.94,84834.01,84861.34,84923.67,84912.01,84922.60,
  84947.61,84957.89,85031.74,84989.13,84972.74,84972.00,85106.00,85149.90,85137.99,85077.04,85106.48,85128.01,
  85264.07,85276.00,85233.84,85265.04,85375.06,85338.01,85264.01,85263.44,85312.01,85274.73,85309.46,85236.43,
  85276.00,85197.26,85127.94,85161.82,85226.00,85228.02,85241.14,85209.99,85187.77,85126.85,85278.44,85347.60,
  85320.01,85342.78,85256.01,85291.10,85243.71,85345.37,85374.00,85317.84,85386.00,85420.00,85319.53,85319.34,
  85325.98,85342.24,85338.84,85387.99,85462.50,85438.86,85428.00,85435.39,85474.30,85758.98,85824.44,86028.03,
  85827.33,85984.98,85865.42,86324.71,86244.82,86376.00,86428.01,86582.01,86688.01,86523.17,86530.00,86359.99,
  86274.00,86622.01,86652.46,86751.22,86944.67,86722.00,86615.31,86668.01,86511.78,86681.99,86522.00,86499.99,
  86454.00,86260.01,86085.03,85966.48,85779.00,85619.68,85538.02,85518.01,85542.02,85784.00,85767.57,85916.88,
  85880.00,85814.01,86260.00,86332.00,86290.00,86389.65,86252.76,86430.00,86431.63,86264.01,86211.00,85967.51,
  85874.01,85985.49,85970.99,86030.00,86064.78,86030.86,86117.14,85947.88,86210.01,86078.01,86216.00,86145.70,
  86050.00,85910.01,85904.01,86128.79,86110.00,85986.00,86432.01,86643.14,86282.00,85757.68,85645.26,85530.01,
  85546.53,85348.69,85269.78,85262.01,85135.52,85188.00,85300.00,85266.00,85366.01,85328.53,85429.24,85449.32,
  85566.01,85617.40,85649.14,85669.10,85728.02,85716.75,85724.00,85680.76,85770.01,85802.73,85783.94,85750.56,
  85804.00,85925.31,85948.99,85964.40,86006.32,85975.67,85928.01,85865.99,85921.93,85838.17,85766.87,85822.72,
  85821.63,85790.63,85902.01,86067.89,85974.00,85664.40,85668.92,85461.53,85630.01,85592.01,85537.93,85528.01,
  85467.02,85474.16,85516.27,85628.01,85587.96,85590.00,85624.01,85709.87,85679.99,85594.00,85518.35,85160.86,
  85262.57,85345.49,85310.00,85376.00,85307.24,85521.97,85555.00,85789.88,85884.56,85962.01,86026.89,85927.67,
  85777.99,85908.10,85992.01,86168.28,86136.40,86191.03,86157.15,86184.74,86199.89,86324.00,86242.01,86382.99,
  86148.05,86264.00,86214.01,86084.95,86022.08,86370.00,86324.01,86321.73,86028.00,86314.18,86595.61,86600.05,
  86272.11,86097.06,85720.65,85800.77,85718.00,85718.93,85587.22,85545.31,85634.53,85600.03,85719.42,85780.38,
  85724.00,85628.83,85507.07,85497.82,85497.91,85500.00,85614.00,85624.01,85606.53,85623.85,85611.41,85561.80,
  85580.01,85584.89,85610.00,85583.50,85488.71,85552.01,85534.53,85497.86,85498.70,85575.35,85549.93,85576.01,
  85414.02,85512.01,85540.01,85453.55,85267.49,85297.31,84391.56,83942.07,83857.12,83816.01,83868.41,83956.00,
  83975.90,84137.54,84150.39,84150.01,84149.83,84117.27,84103.06,84175.05,84194.00,84228.00,84332.85,84296.81,
  84191.94,84332.01,84229.67,84265.72,84228.07,84309.88,84145.17,84055.07,84052.73,84009.62,83952.42,83926.27,
  83853.06,83782.03,83804.00,83836.01,83876.01,83644.49,83747.06,83834.00,83738.01,83654.47,83740.15,83656.00,
  83482.12,83514.44,83491.97,83387.47,83326.01,83099.99,83192.01,83178.25,83076.00,82992.33,83010.45,83078.00,
  83065.44,83324.67,83454.24,83516.79,83568.69,83464.03,83386.09,83528.00,83214.00,83118.00,83158.99,83358.00,
  83368.01,83311.59,83422.02,83400.00,83452.33,83457.39,83434.68,83546.61,83567.44,83393.10,83432.01,83375.85,
  83334.77,83200.00,83159.21,83225.44,83293.68,83291.65,83225.89,83181.10,83367.01,83338.89,83321.81,83258.25,
  83250.01,83280.00,83369.84,83382.01,83286.01,83262.42,83099.21,83106.48,83165.38,83256.01,83168.01,82927.92,
  82964.01,82844.16,82757.00,82729.61,82878.15,82525.58,82652.01,82774.40,82926.64,82888.00,82684.01,82911.93,
  82599.65,82696.84,82885.38,83060.49,83148.82,83096.30,82998.75,82958.00,82989.58,82850.05,82866.05,83037.03,
  83030.01,83116.01,83119.48,83070.13,82784.00,82711.50,82734.00,82472.77,82554.00,82621.43,82506.01,82408.01,
  82472.00,82356.01,82310.00,82476.01,82362.01,82034.38,82182.01,82538.39,82722.15,82562.01,82704.00,82163.11,
  81356.20,81236.66,81037.99,81029.00,81307.83,81288.00,80953.84,80931.21,80740.16,80845.29,80748.46,80806.88,
  81442.88,81534.00,81512.00,81507.04,81696.00,81744.00,81775.52,81891.00,81768.00,81822.67,81814.00,81753.36,
  81680.29,81699.54,81713.98,81834.00,81787.75,81924.00,81896.73,81842.01,81840.00,81812.00,81754.45,81839.11,
  81747.86,81839.76,81808.00,81732.01,81820.00,81982.01,81974.00,82028.49,81918.01,82043.33,82113.40,82084.01,
  82226.76,82399.00,82427.72,82514.42,82434.08,82336.80,82250.01,82374.01,82532.62,82509.16,82352.39,82470.04,
  82482.08,82593.63,82574.75,82533.16,82523.26,82548.35,82664.01,82692.65,82560.00,82580.74,82704.00,82578.01,
  82648.01,82624.05,82658.01,82726.40,82654.01,82450.00,82567.04,82514.02,82601.27,83002.00,83246.82,83290.00,
  83109.71,83046.18,83031.68,83052.24,82975.98,82564.01,82627.60,82866.00,83168.00,83068.00,83040.20,82850.00,
  82908.00,83006.01,82884.00,82934.01,82731.28,82731.11,82746.00,82625.85,82676.68,82699.89,82717.85,82666.00,
  82515.00,82478.01,82458.73,82521.78,82452.01,82386.60,82337.03,82412.01,82397.48,82415.92,82514.01,82569.10,
  82582.01,82540.00,82536.78,82446.14,82524.01,82640.24,82635.95,82628.04,82619.99,82647.31,82635.55,82638.00,
  82618.53,82550.00,82564.35,82682.01,82623.66,82664.28,82694.00,82685.29,82627.59,82633.38,82619.96,82587.37,
  82589.16,82562.37,82596.83,82710.00,82659.02,82676.01,82686.87,82708.01,82668.55,82783.37,82844.01,82766.06,
  82780.02,82857.18,82738.01,82664.01,82640.00,82768.00,82807.47,82850.00,82827.42,82801.98,82850.00,82894.01,
  82910.63,82896.03,82859.12,82830.00,82799.53,82819.33,82863.00,82804.77,82810.19,82898.00,82879.71,82873.44,
  82855.01,82854.01,82808.00,82819.83,82847.80,82788.14,82830.26,82791.21,82946.00,83034.00,82987.14,82976.13,
  82986.01,83039.73,83048.75,83038.01,83007.93,83051.09,83011.69,83065.81,83063.12,83140.01,83118.00,83063.71,
  83021.03,83026.15,83034.01,83034.01,83042.70,83087.03,83085.43,83054.43,83035.40,83068.01,83040.01,83019.99,
  83049.44,83078.69,83040.00,83036.01,83050.01,83050.00,83088.01,83055.41,83048.45,83016.14,82988.36,83030.18,
  82978.68,82962.01,82968.04,82995.13,83028.72,83018.16,83037.63,83053.44,83043.00,83119.16,83097.39,82976.78,
  82926.01,82982.00,82820.01,82858.01,82904.00,82999.15,83028.18,83044.51,83077.77,83076.60,83054.66,83054.66,
  83068.01,83134.95,83170.65,83149.53,83078.00,83016.01,83025.02,83053.34,83045.73,83086.00,83047.00,83047.00,
  83048.39,83057.03,83040.00,83034.01,83002.30,82976.05,82991.71,83012.29,83064.01,83054.01,83164.00,83222.00,
  83134.00,83170.00,83112.01,83097.60,83089.74,83092.00,83083.10,83100.00,83102.00,83142.01,83129.92,83134.00,
  83150.00,83425.83,83908.89,83862.54,83930.93,83938.01,83916.01,83842.30,83996.54,84000.00,83824.00,83844.01,
  83874.71,83766.01,83678.01,83708.61,83684.00,83720.42,83669.23,83717.99,83642.00,83679.28,83678.72,83556.10,
  83444.91,83542.08,83529.47,83622.01,83648.01,83687.97,83652.01,83696.00,83728.01,83694.54,83773.12,83782.01,
  83848.21,83866.00,83962.66,83965.11,83802.32,83678.55,83667.98,83778.47,83860.00,83896.65,83836.01,83695.23,
  83664.00,83604.39,83613.06,83543.72,83702.01,84112.76,84148.81,84222.01,84017.32,83970.47,84022.00,83862.00,
  83778.13,83980.00,84224.01,84323.70,84126.54,83962.00,83991.51,83725.94,83679.06,83610.34,83506.00,83589.61,
  83460.15,83372.00,83556.01,83530.01,83500.01,83520.29,83500.72,83413.00,83448.00,83388.57,83396.60,83371.65,
  83150.76,82860.01,82759.02,82583.87,82560.01,82708.00,82968.61,82924.00,82960.01,82686.00,82592.01,82745.57,
  82690.00,82710.72,82730.50,82894.00,82830.18,82803.68,82510.59,82620.70,82458.01,82479.91,82504.00,82516.74,
  82506.02,82472.00,82448.00,82392.50,82720.26,82797.11,82861.80,82965.34,83068.36,83117.58,83096.61,82903.65,
  82929.47,82728.00,82574.18,82723.98,82605.00,82593.57,82157.66,82050.07,82061.60,81859.20,81850.00,81576.10,
  81469.29,81384.39,81442.56,81869.44,82081.86,82368.65,82442.21,82727.08,82754.01,82888.01,82930.00,82874.04,
  82970.35,83217.70,83331.17,83312.43,83379.22,83462.90,83453.87,83725.96,83740.00,83587.45,83681.87,83626.28,
  83718.01,83722.00,83774.70,83761.00,83738.00,83855.39,83870.89,84168.00,83930.01,83807.81,83587.14,83558.21,
  83448.63,83610.00,83624.01,83521.45,83462.01,83278.35,83341.42,83242.01,83540.52,83558.00,83360.01,83291.99,
  83407.19,83232.25,83360.00,83224.01,83432.01,83322.82,83278.01,83698.01,83652.00,83689.01,83530.01,83673.28,
  83552.00,83354.37,83434.57,83450.59,83518.00,83449.14,83383.41,83188.01,83238.70,83209.68,83095.88,83170.04,
  83082.00,83097.99,83170.14,83195.87,83256.53,83176.57,83299.45,83263.42,83220.00,83370.23,83415.32,83376.01,
  83341.66,83467.27,83533.04,83429.25,83450.01,83533.46,83526.00,83287.80,83174.33,83255.01,83169.00,83394.00,
  83462.01,83613.47,83417.36,83338.00,83326.38,83322.37,83328.01,83357.55,83310.38,83398.01,83650.01,83723.34,
  83780.00,83820.53,83700.01,83721.99,83797.99,83738.10,83743.01,83534.85,83609.99,83550.01,83466.04,83585.28,
  83494.01,83494.03,83439.10,83513.83,83474.00,83439.89,83582.28,83922.47,83839.66,83478.01,83432.24,83478.00,
  83258.39,83306.76,83251.82,83316.01,83356.00,83398.05,83470.00,83463.18,83372.00,83442.01,83465.94,83828.57,
  83860.01,82846.69,82743.75,82407.49,82661.52,82882.01,82324.16,82118.09,82053.94,81850.09,81975.00,81860.03,
  81959.00,81692.00,81641.44,81626.27,81738.63,81958.30,82012.61,81955.38,81891.34,81774.71,81587.10,81666.01,
  81649.98,81586.00,81724.00,81799.52,81800.74,81743.38,81840.53,81948.93,81909.00,81758.01,81784.05,81764.00,
  81861.74,81832.23,81778.46,81728.00,81614.47,81485.69,81660.01,81708.01,81540.03,81606.01,81682.01,81815.43,
  81779.10,81545.17,81656.01,81729.55,81590.00,81847.99,81640.01,81458.01,80855.25,81333.33,81538.01,81271.94,
  81048.82,80831.57,80928.00,80926.00,81374.98,81598.00,81597.32,81178.52,81116.01,81019.73,80591.73,80779.51,
  80970.00,80950.00,80892.93,80963.57,81154.53,81417.82,81541.34,81316.90,81288.64,81243.47,81380.29,81409.05,
  81288.04,81262.01,81265.04,81095.68,81014.27,80905.82,81043.87,81044.31,81050.87,81118.00,80980.01,80996.00,
  81076.37,80892.01,80552.11,80545.83,80236.72,80716.01,80208.89,81076.30,81171.11,81500.00,81871.95,82302.00,
  82340.00,82382.99,82418.00,82466.00,82074.01,82117.53,82108.01,82310.00,82383.99,82480.56,82439.70,82138.00,
  82194.01,82323.58,82409.99,82475.58,82498.00,82411.21,82384.73,82304.00,82393.11,82386.00,82113.93,82167.85,
  82306.48,82280.24,82425.10,82468.04,82502.87,82480.01,82460.01,82199.77,82241.88,82176.35,82245.93,82372.15,
  82397.90,82417.41,82344.00,82408.01,82196.01,82170.96,82092.01,82155.26,82080.01,82198.00,82040.86,82180.00,
  82040.37,81888.05,82126.01,82039.64,82094.24,82054.04,82159.07,82298.00,82201.54,82090.63,82162.86,82024.01,
  82057.47,82150.00,82180.01,82193.05,82217.99,82228.31,82290.00,82256.88,82269.31,82319.18,82248.09,82272.31,
  82160.00,82142.00,82017.96,81926.01,82024.00,82218.01,82218.82,82664.22,82832.01,82693.59,82640.73,82239.42,
  82342.01,82282.00,82052.49,82050.00,82018.00,81987.70,82032.00,82216.17,82350.01,82320.00,81974.45,81726.66,
  81583.16,81667.59,81353.14,81599.51,81655.59,81549.73,81436.11,81156.17,80895.47,81534.53,81217.13,81326.00,
  81413.38,81107.59,81145.73,81403.21,81604.00,81355.67,81589.86,81578.75,81648.90,81716.01,81727.84,81717.35,
  81727.23,81714.01,81684.00,81772.87,81790.48,81762.02,81781.18,81774.07,81650.01,81624.09,81615.64,81633.35,
  81595.85,81572.01,81571.65,81567.45,81540.91,81544.01,81538.00,81626.01,81430.01,81468.01,81478.01,81461.52,
  81593.15,81608.46,81573.58,81566.35,81542.18,81566.81,81536.08,81639.35,81614.83,81604.86,81574.99,81614.83,
  81623.41,81630.01,81640.00,81654.00,81657.14,81704.00,81738.87,81730.54,81720.94,81679.98,81723.16,81733.35,
  81660.78,81673.54,81610.31,81590.95,81649.91,81650.26,81640.00,81652.37,81570.53,81593.86,81576.33,81556.58,
  81553.53,81525.95,81520.00,81500.00,81531.11,81484.01,81500.00,81492.00,81562.01,81578.58,81584.47,81598.01,
  81511.06,81468.48,81355.20,81390.01,81327.37,81309.99,81258.79,81294.02,81279.66,81296.39,81383.24,81512.78,
  81559.85,81545.00,81509.86,81530.04,81500.01,81626.54,81600.00,81633.27,81636.72,81645.00,81657.86,81665.72,
  81129.20,81120.01,81139.36,81350.65,81308.72,81419.33,81355.91,81348.03,81284.84,81360.29,81491.04,81472.00,
  81442.87,81479.27,81542.73,81556.37,81580.54,81862.26,81657.38,81673.09,81746.65,81741.08,81830.84,81930.29,
  81849.09,81975.64,81960.00,81898.12,81919.08,81802.65,81801.00,81833.40,81746.00,81681.08,81734.46,81746.70,
  81701.15,81763.66,81723.87,81742.38,81719.71,81700.85,81681.14,81689.78,81703.97,81728.32,81731.79,81975.36,
  82023.11,82195.77,82152.56,82208.46,82250.20,82190.42,82093.75,82097.99,82104.03,82030.01,82069.72,82057.53,
  82029.98,81935.43,81982.61,81913.05,81567.24,81451.57,81540.15,81284.32,81287.10,81143.32,81103.25,81161.48,
  81167.25,81050.07,81178.18,81172.12,81131.83,81109.52,81080.26,81185.01,81173.00,81155.33,81193.87,81183.08,
  81171.40,81136.08,81194.07,81160.39,81070.85,80846.94,80880.02,80868.01,80943.34,80847.03,80963.11,81041.22,
  80994.76,81139.13,81222.32,81591.84,81572.45,81808.96,81763.76,81768.69,82165.67,82106.00,82116.00,82135.59,
  82184.82,82424.00,82302.44,82478.00,82466.17,82520.41,82443.86,82574.01,82376.00,82563.28,82718.69,82628.00,
  82572.44,82529.66,82530.82,82489.69,82504.28,82783.71,82783.54,82636.66,82681.37,82676.25,82756.38,82773.36,
  82741.56,82823.89,82852.62,82828.17,82884.01,82886.00,82716.68,82683.75,82778.43,82890.01,82821.41,82828.00,
  82979.25,83005.66,82757.99,82688.67,82332.36,82400.01,82424.01,82204.71,82233.79,82316.01,82356.86,82514.48,
  82560.01,82580.01,82600.01,82530.01,82500.01,82308.01,82125.85,82250.01,82142.01,82008.07,82304.00,82230.00,
  82396.01,82080.00,81942.44,82059.26,82040.01,82027.99,81980.09,81937.54,81982.02,81970.01,81936.00,82042.01,
  81831.93,81928.01,81966.00,81895.27,81982.59,82073.99,81880.82,82001.95,82021.35,82022.00,82022.06,82175.91,
  82078.89,82054.01,82042.02,82145.98,82128.01,82090.16,82055.35,82027.73,82036.00,82069.39,81938.40,81784.39,
  81571.41,81691.97,81736.93,81272.26,81452.85,81697.22,81798.15,81673.18,81715.71,81630.18,81792.65,81912.62,
  81877.41,82014.14,82138.42,82128.26,82079.31,82074.00,82092.06,82027.97,81990.01,81938.58,81724.00,81649.29,
  81784.00,81860.01,81808.19,81760.00,81631.46,81572.94,81567.39,81431.07,81542.82,81562.68,81542.80,81418.24,
  81448.96,81412.22,81497.98,81618.00,81615.42,81532.00,81556.01,81604.33,81476.01,81580.45,81504.32,81375.68,
  81558.69,81696.01,81620.26,81414.00,81426.45,81648.02,82149.20,83237.82,82977.06,83132.39,83276.75,82418.20,
  82486.73,82487.58,82617.68,82547.20,82493.91,82572.12,82778.39,82804.14,82737.87,82809.67,82820.33,82658.01,
  82547.75,82475.47,82538.73,82536.07,82432.56,82614.01,82606.01,82642.69,82658.09,82742.01,82848.01,82929.32,
  82914.44,82863.59,82975.01,83096.26,83036.78,83012.00,83101.33,82979.01,82918.03,83000.00,83028.15,83083.99,
  83186.01,83139.06,83029.84,82835.47,82960.01,82986.00,83002.00,82790.01,82757.91,82783.34,82804.22,82786.73,
  82789.16,82752.01,82733.82,82804.01,82825.99,82777.66,82816.01,82892.50,82892.01,82724.00,82672.00,82664.01,
  82721.99,82830.33,82808.89,82817.38,83099.99,83163.25,83153.78,83192.72,83243.95,83352.00,83247.72,83539.01,
  83598.01,83423.02,83425.46,83326.32,83308.00,83479.73,83400.01,83438.01,83491.19,83482.01,83500.01,83549.99,
  83621.43,83624.00,83504.00,83830.00,83750.01,83668.00,83826.01,83913.91,83905.35,84218.42,84575.71,84706.70,
  84429.93,84489.99,84540.01,84599.45,84722.01,84678.00,84552.00,84419.82,84562.01,84595.44,84680.57,84722.26,
  84754.00,84706.23,84416.47,84350.44,84488.00,84530.01,84489.59,84521.70,84541.90,84716.25,84685.38,84694.30,
  84786.27,84799.99,84843.71,84756.00,84608.23,84529.74,84448.16,84382.01,84297.09,84251.44,84093.42,84275.44,
  84235.25,84338.74,84201.18,84276.49,84345.58,83780.38,83403.66,83312.94,82944.95,82893.86,82916.91,82824.31,
  82748.48,82931.94,82925.14,82905.76,82891.69,82783.11,82910.00,82769.74,82942.01,82786.68,82816.50,82783.40,
  82570.35,82513.10,82491.56,82342.29,82274.74,82287.47,82239.46,82224.82,82057.25,82014.44,81861.24,81889.80,
  81772.01,81793.89,81949.46,82060.00,82045.69,82080.01,82041.45,81968.62,81884.53,81888.04,81750.01,81801.49,
  81850.00,81736.70,81687.23,81605.53,81844.53,81740.01,81700.01,81667.77,81690.01,81898.01,81882.00,81456.57,
  81545.05,81530.39,81681.69,81621.88,81623.36,81431.79,81284.01,81170.17,81402.00,81339.05,81211.93,81100.01,
  81199.19,81342.01,81379.92,81344.00,81494.02,81414.46,81494.39,81440.82,81364.02,81298.01,81279.07,81459.83,
  81540.22,81463.59,81484.98,81460.01,81384.52,81321.12,81351.37,81375.03,81320.44,81357.82,81416.09,81247.82,
  81223.12,81485.77,81455.93,81442.01,81488.00,81492.01,81356.70,81405.81,81638.01,81869.38,81974.01,81881.77,
  81784.01,81921.07,81889.32,81756.00,81698.01,81686.01,81587.32,81854.92,81644.00,81806.53,81850.00,81910.00,
  81848.31,81888.01,81891.98,81807.31,81734.56,81702.92,81579.52,81770.50,81830.02,81852.14,81762.52,81792.01,
  81644.43,81680.79,81676.26,81812.63,81730.08,81694.02,81692.01,81602.14,81673.16,81706.01,81726.10,81512.60,
  81705.70,81778.00,81748.17,81652.01,81702.00,82001.31,82008.95,81669.62,81466.01,81844.99,81784.01,81486.01,
  81595.91,81476.01,81692.01,81580.01,81503.44,81757.08,81715.24,81797.99,81629.99,81578.01,81649.25,81609.07,
  81562.01,81498.00,81440.01,81300.01,81348.00,81334.99,81282.33,81367.99,81424.39,81490.01,81403.30,81424.57,
  81396.01,81349.17,81378.69,81340.77,81350.01,81111.31,80832.13,80672.00,80951.80,80990.06,81189.43,80946.41,
  80797.48,80645.36,80624.90,80764.64,80814.01,80847.24,80936.01,80936.05,80958.57,80936.37,80995.78,80980.00,
  80970.01,80960.71,80977.92,80907.99,80865.36,80888.01,80880.01,80851.68,80762.00,80767.67,80776.01,80777.47,
  80786.38,80772.00,80790.01,80814.24,80812.00,80842.11,80732.01,80779.00,80808.85,80642.46,80715.62,80650.01,
  80591.46,80490.01,80630.95,80604.46,80614.09,80675.83,80662.01,80663.94,80581.94,80622.09,80599.41,80640.43,
  80787.03,80776.43,80782.01,80769.95,80782.00,80701.34,80691.86,80536.96,80291.70,80245.75,80214.37,79716.57,
  79361.64,79449.90,79803.75,79848.56,79660.57,79880.89,80219.31,80156.75,80200.00,80155.75,80276.10,80356.16,
  80402.77,80357.55,80538.01,80512.30,80542.00,80544.72,80489.11,80564.36,80529.01,80554.68,80521.99,80340.00,
  80469.76,80353.57,80418.01,80488.65,80500.00,80586.18,80605.60,80606.32,80627.92,80860.01,80888.16,80779.91,
  80870.11,80878.85,80877.25,80800.01,80810.00,80868.06,80902.01,80868.68,80849.78,80956.14,80920.00,80972.29,
  80951.54,80931.30,80862.98,80846.01,80878.00,80936.01,80923.19,80909.35,80824.08,80582.71,80607.65,80634.00,
  80636.27,80520.60,80496.00,80626.29,80600.00,80709.50,80672.83,80622.84,80392.60,80496.93,80404.96,80171.95,
  80186.94,80270.91,80328.32,80400.27,80339.88,80325.07,80281.07,80337.28,80413.53,80534.39,80580.97,80469.83,
  80336.74,80416.01,80454.00,80424.89,80283.55,80398.00,80386.09,80409.03,80337.49,80420.05,80649.99,80696.00,
  80579.47,80666.93,80636.11,80609.03,80574.70,80611.07,80806.01,80790.02,80774.00,80824.80,80796.00,80708.00,
  80670.01,80665.38,80666.69,80607.13,80549.01,80614.52,80567.47,80612.00,80548.00,80481.39,80492.85,80503.06,
  80520.52,80394.85,80276.01,80422.00,80505.43,80562.01,80465.34,80470.00,80074.78,80070.71,80154.09,80108.39,
  80272.85,80170.00,80168.00,80068.01,79999.98,79518.24,79756.51,79800.01,79600.00,79588.36,79580.52,79702.82,
  79658.00,79600.01,79598.02,79940.01,79935.60,80002.27,80134.01,80148.01,80172.00,80235.88,80263.32,80099.58,
  79976.01,79981.98,80130.01,80114.01,80018.57,80117.62,80046.71,79749.99,80219.99,80309.20,80235.14,80233.36,
  80521.84,80550.01,80538.53,80451.86,80408.00,80442.84,80370.01,80278.26,80346.01,80388.28,80416.01,80391.93,
  80517.89,80342.38,80332.71,80172.00,79952.00,79773.72,79702.63,79954.01,79873.02,80064.72,80411.37,80501.70,
  80582.01,80700.00,80427.69,80225.51,80004.01,79884.00,80236.25,80498.00,80330.01,80229.32,80334.01,80272.00,
  80246.69,80178.07,79992.01,80106.02,79964.00,80060.29,80020.01,79958.01,79877.29,79836.23,79864.94,79952.00,
  80067.34,80128.00,80105.24,79994.27,79986.03,80003.00,80001.86,79882.01,80074.00,80142.82,80150.56,80227.01,
  80285.01,80275.00,80223.79,80336.01,80176.61,80294.53,80071.43,80089.44,79967.01,79943.68,79818.02,79700.01,
  79799.68,79927.93,79819.56,79827.23,79741.13,79644.94,79759.26,79812.13,79789.10,79887.05,79976.80,79929.40,
  79754.01,79716.93,79669.99,79606.19,79727.30,79664.01,79806.72,79860.06,79808.44,79777.20,79871.15,79752.01,
  79705.56,79702.09,79776.99,79510.01,79647.52,79924.53,79968.01,79936.43,79902.52,79886.77,79910.01,79923.63,
  80248.16,80344.96,80365.66,80261.26,80155.74,80223.71,80045.00,80132.00,80296.06,80285.36,80356.23,80309.38,
  80500.00,80594.81,80562.27,80461.29,80595.83,80563.75,80662.00,80634.01,80758.04,80697.52,80507.74,80637.99,
  80622.01,80680.43,80624.00,80680.12,80662.01,80805.48,80817.76,80779.99,80705.52,80690.39,80797.11,80738.84,
  80743.19,80957.15,80913.37,80915.20,80923.88,80889.90,80905.75,80929.32,80942.08,80949.86,80909.77,80799.99,
  80786.01,80748.00,80747.14,80657.86,80789.73,80964.79,80952.01,81044.02,80935.18,80951.77,80950.59,80952.98,
  81109.99,81200.01,81145.11,80983.26,80963.12,81006.18,80994.00,80971.22,80947.37,80957.73,80900.57,80966.00,
  80934.01,80935.58,80867.61,80930.07,80946.45,80976.07,81082.00,81170.01,81471.36,81681.45,81479.02,81537.05,
  81478.01,81527.79,81550.00,81516.96,81536.03,81574.01,81500.01,81368.79,81404.02,81392.58,81341.96,80927.82,
  80969.47,80832.01,80749.78,80736.46,80638.01,80757.89,80740.01,80654.01,80558.29,80568.01,80599.27,80691.25,
  80714.02,80620.01,80553.13,80575.17,80524.01,80450.00,80626.01,80511.03,80573.08,80744.03,80860.01,80832.00,
  80946.01,81182.46,81011.68,81133.05,81199.50,81332.90,81585.39,81280.01,81125.07,81095.04,81329.72,81367.11,
  81206.35,81249.50,81370.01,81287.92,81274.66,81327.35,81276.01,81330.33,81358.00,81320.01,81343.50,81319.34,
  81221.38,81170.42,81106.15,80984.39,80905.96,80557.01,80019.56,79924.32,79944.69,79714.01,79964.00,79925.01,
  79834.42,79894.01,79858.01,79880.00,79916.23,80060.00,80256.22,80444.52,80385.86,80325.17,80234.14,80152.01,
  80131.99,80006.00,79968.94,79892.35,79874.01,79875.27,79861.89,80028.10,80055.53,79999.82,80070.01,80199.20,
  80143.68,80212.00,80207.40,80151.17,80135.79,80262.00,80285.00,80219.85,80150.01,80187.34,80170.02,80105.73,
  80124.01,80128.01,80058.01,80116.00,80258.01,79953.74,80305.21,80443.33,80427.21,81239.80,81178.32,81589.78,
  81431.00,81750.00,81777.74,81720.01,81423.98,81404.99,81269.56,80961.44,81089.31,80894.01,80891.82,80872.01,
  80784.00,80702.01,80864.01,80802.01,80839.67,80868.02,80848.64,80438.13,80395.81,78884.52,78851.99,79224.95,
  79340.27,79169.86,79033.28,78817.09,79023.21,79009.01,79011.31,78858.91,78743.76,78396.89,77991.89,77923.04,
  77020.22,77114.81,77252.14,77319.87,76938.59,77081.78,76837.04,77044.62,77320.55,77550.01,77436.43,77381.51,
  77649.23,78136.49,78235.15,78211.00,78388.40,78338.99,78280.01,78577.31,78686.35,78748.93,78554.01,78649.67,
  78702.00,78551.79,78651.94,78400.95,78500.01,78092.61,78185.38,78130.98,78014.00,77962.01,78030.94,77786.09,
  77769.91,77730.31,77700.00,77463.98,77402.00,77700.11,77831.02,77696.81,77794.27,77451.77,77382.01,77566.00,
  77466.00,77333.63,77476.15,77343.36,77284.00,76984.73,77174.00,76772.00,76896.46,77000.00,77251.95,77754.50,
  77632.00,77506.00,77622.00,77604.00,77620.00,77480.01,77352.67,77261.54,77353.86,77331.94,77192.45,77140.01,
  76918.91,76725.31,76661.13,76548.01,76593.24,76654.01,76942.57,76982.01,77008.01,77068.00,76938.01,76706.01,
  76873.24,76856.01,76721.99,76892.81,76894.00,76994.13,76970.35,77090.01,77184.01,77364.01,77368.77,77358.00,
  77322.03,77432.51,77568.81,77532.00,77421.50,77464.01,77405.99,77425.66,77400.01,77454.00,77452.00,77319.61,
  77363.76,77232.01,77170.74,77207.18,77284.01,77163.99,77193.47,77226.02,77277.08,77328.49,77270.01,77300.02,
  77290.13,77350.85,77388.85,77429.61,77430.01,77340.01,77356.00,77427.56,77380.01,77299.87,77358.26,77428.01,
  77456.49,77434.00,77473.28,77480.01,77528.00,77500.00,77424.17,77437.72,77460.99,77599.98,77618.97,77614.00,
  77598.91,77583.72,77557.45,77504.69,77490.85,77565.76,77543.02,77514.01,77469.57,77539.99,77440.00,77478.15,
  77500.00,77610.56,77622.01,77639.50,77630.01,77599.99,77626.27,77644.01,77612.01,77650.00,77718.90,77728.00,
  77744.00,77711.98,77635.25,77691.58,77599.15,77620.66,77588.83,77608.00,77592.03,77590.01,77565.87,77477.24,
  77528.45,77549.30,77682.01,77659.32,77677.00,77668.01,77548.01,77541.25,77531.00,77523.86,77582.02,77538.00,
  77621.71,77650.81,77690.41,77704.01,77664.00,77766.00,77728.38,77760.88,77727.53,77733.41,77742.02,77802.01,
  77778.00,77848.01,77802.00,77767.30,77843.01,77857.65,77820.73,77849.25,77847.72,77826.01,77922.00,78048.73,
  77977.01,77929.99,78035.60,77932.00,77913.19,77910.41,77991.28,77940.89,78019.49,78191.08,78284.98,78211.98,
  78034.73,78066.77,78125.26,78161.65,78125.70,78044.70,78037.88,77999.99,78006.64,77961.99,77962.62,77950.19,
  77850.29,77912.63,77890.02,78000.00,77980.00,77961.22,78035.45,78066.01,78028.00,78066.01,78055.84,78081.99,
  78072.01,78062.00,77988.03,78008.62,78106.76,78090.01,78149.99,78161.03,78145.30,78076.20,77980.54,77966.85,
  77947.18,77958.13,77892.00,77721.29,77830.01,77784.66,77799.29,77779.11,77801.28,77878.00,77906.33,77905.81,
  77920.01,77954.01,77889.64,77815.09,77689.70,77817.98,77823.88,78138.11,78101.84,78336.71,78354.00,78161.49,
  78198.01,78120.01,78138.00,78485.44,78499.99,78588.00,78415.63,78388.02,78532.40,78458.69,78458.02,78531.57,
  78688.00,78664.08,78634.01,78684.00,78614.51,78480.01,78414.45,78326.43,78369.58,78470.72,78377.96,78316.89,
  78191.73,78161.23,78168.01,78140.64,78116.01,78052.00,78113.85,78144.42,78158.01,78302.01,78246.86,78258.24,
  78142.99,78099.65,78082.91,77994.00,77982.05,77994.61,77973.99,77960.01,77851.23,77883.57,77894.16,78043.94,
  78000.01,77880.33,77808.01,77748.02,77712.00,78164.01,77944.01,77899.64,77792.01,77851.18,77869.12,77976.01,
  77942.01,78009.58,77519.24,77414.97,77331.80,77537.95,77501.73,77436.31,77169.22,77012.13,77154.15,77244.01,
  76972.75,76940.77,77022.00,77002.55,77010.01,76804.00,77096.29,76918.31,77014.00,76896.00,76779.73,76844.00,
  76798.01,76970.39,76838.01,76876.48,76877.48,76835.94,76933.48,76790.45,76772.01,76835.15,76816.00,76816.00,
  77060.00,77052.01,77128.01,77222.75,77292.01,77141.93,77114.01,76991.86,76977.83,76923.60,76705.58,76923.50,
  76818.69,76752.63,76937.05,76924.81,77114.86,76974.14,76944.26,76805.97,76725.09,76745.04,76656.71,76447.41,
  76719.79,76668.66,76579.76,76578.17,76892.00,76850.37,76829.55,76822.00,76660.79,76550.02,76644.01,76784.01,
  76908.11,77042.00,77070.99,77027.65,77044.00,77060.01,77132.59,77193.60,77204.94,77095.48,77108.37,77192.01,
  77396.00,77388.00,77427.59,77353.67,77663.47,77622.00,77400.01,77260.01,77150.01,77372.60,77394.01,77426.04,
  77364.00,77608.01,77688.47,77632.01,77558.01,77475.05,77732.00,77750.40,77685.29,77667.90,77644.43,77692.01,
  77670.02,77719.51,77584.00,77526.01,77610.56,77600.00,77612.00,77616.01,77769.99,77808.01,77860.01,77879.10,
  77894.01,78041.86,77902.52,77812.98,77782.97,77818.01,77875.86,77874.00,77919.46,77801.29,77453.86,77336.01,
  77216.03,76911.14,77244.14,76909.61,76967.24,76902.81,77035.21,76962.53,76784.71,76671.99,76170.85,75910.61,
  76349.99,76300.00,76496.04,76873.42,76809.38,76983.11,77390.01,77378.01,77409.16,77794.01,77748.09,77784.01,
  77964.01,77908.01,78007.91,78132.71,78310.01,78181.85,78140.00,78424.01,78378.96,78422.07,78500.00,78439.69,
  78358.16,78431.27,78400.00,78533.72,78605.00,78529.63,78608.86,78604.01,78664.01,78654.93,78477.25,78076.15,
  78288.15,78270.01,78298.00,78388.00,78451.93,78391.84,78364.01,78362.01,78321.25,79457.25,79347.33,80845.54,
  80609.85,80274.01,80296.01,80542.00,80604.00,80680.24,80538.01,80302.01,80450.67,80376.00,80427.66,80673.49,
  80600.01,80365.43,80351.49,80272.37,80315.58,80159.81,79997.80,80112.01,80214.01,80142.00,80138.00,80278.01,
  80118.00,80204.00,80240.18,80463.01,80666.51,80940.00,80724.81,80536.01,80478.85,80700.01,80504.01,80700.01,
  80704.89,80772.01,80547.27,80527.35,80387.86,80739.99,80681.88,80734.00,80686.01,80644.00,80565.79,80619.44,
  80691.20,80731.16,80543.11,80437.09,80444.04,80691.02,80520.30,80488.00,80465.07,80485.00,80400.01,80483.10,
  80552.01,80522.00,80649.36,80653.20,80553.54,80425.31,80358.95,80524.00,80583.00,80514.51,80494.04,80324.57,
  80300.00,80297.93,80438.02,80376.80,80486.99,80318.57,80276.08,80318.67,80272.01,80355.22,80390.01,80241.92,
  80070.29,79698.00,79662.01,79690.77,79672.71,79742.01,79662.01,79399.46,79487.26,78874.01,78288.27,77019.91,
  76430.88,76409.67,76029.79,76341.27,76854.98,76454.24,76388.00,76181.95,75921.90,75980.00,75952.45,76144.01,
  76176.01,76208.01,76090.01,76244.01,76034.00,76426.00,76368.25,76118.46,76081.94,76194.18,76235.50,76059.46,
  75994.01,75948.00,75855.56,76114.00,76011.30,75843.16,75718.01,75409.42,75880.00,76084.00,76088.01,76132.01,
  76183.93,76416.24,76332.56,76328.93,76069.37,76120.02,76130.01,76135.80,76190.01,76120.07,76195.62,76138.02,
  75978.01,75904.04,75912.71,75744.01,75666.01,75764.00,75765.00,75578.27,75507.81,75625.79,75698.00,75472.81,
  75664.87,75728.00,75707.47,75389.73,75359.36,75723.00,75615.55,75673.32,75655.72,75713.87,75680.00,76124.70,
  76155.99,76126.34,76185.01,76188.01,76178.00,76231.24,76072.00,75999.38,76110.00,76168.00,76147.73,76134.27,
  76331.29,76220.00,76039.72,75906.01,76044.01,75804.43,75894.00,75609.65,75635.71,75741.31,75543.49,75849.00,
  75652.01,75730.01,75866.01,75527.50,75790.01,75664.01,76014.00,75961.93,75888.01,75657.13,75781.60,75828.01,
  75856.01,75883.42,75798.00,75777.02,75704.93,75790.63,75888.01,75853.17,75820.01,75905.45,75882.00,75910.01,
  75793.66,75834.41,75928.00,76006.69,76056.01,76056.00,75913.96,75894.48,75931.18,75957.41,75844.00,75962.02,
  75935.06,75926.00,75909.95,75910.01,75909.00,76011.80,76038.10,76100.00,76068.00,76050.01,76041.80,76077.87,
  76000.00,75793.41,75893.66,75864.03,75855.29,75879.53,75906.67,75924.01,76022.74,76001.92,76034.01,76050.00,
  76060.60,76046.99,76056.11,76014.90,76020.01,76039.47,76094.95,76119.90,76119.99,76138.63,76195.00,76193.61,
  76079.20,76092.38,76053.50,76040.34,75971.63,75976.36,75996.00,75979.86,75975.28,76019.11,75984.50,76007.33,
  76007.06,75845.12,75899.67,75843.99,75901.81,75941.45,75936.02,75945.79,75937.68,75956.00,75948.54,75873.48,
  75858.95,75814.92,75758.01,75781.00,75695.90,75777.01,75743.42,75814.39,75797.66,75858.01,75847.40,75866.33,
  75803.75,75830.76,75802.58,75795.74,75799.10,75751.16,75805.19,75798.99,75753.88,75728.00,75698.28,75622.00,
  75637.95,75702.00,75747.98,75732.99,75724.00,75797.23,75775.91,75782.00,75788.01,75864.36,75867.59,75816.01,
  75796.05,75755.64,75798.85,75830.00,75776.99,75779.41,75750.00,75695.61,75734.00,75700.00,75787.00,75908.01,
  75880.01,75869.94,75918.01,75929.63,75943.95,75904.35,75865.54,75909.94,75877.93,75810.02,75830.44,75779.99,
  75845.50,75780.01,75831.12,75861.55,75849.41,75909.91,75975.64,75918.15,75889.95,75928.37,75942.24,75889.67,
  75899.22,75959.46,75933.46,75889.78,75880.01,75898.00,75894.45,75950.01,75982.01,75986.55,75981.09,75963.18,
  75984.80,75928.94,75980.01,76123.69,76064.01,75939.52,75930.02,75973.00,75957.25,76001.95,76039.81,76032.36,
  76064.03,76083.94,76073.74,76034.28,76053.49,76004.00,75780.22,75690.00,75690.14,75763.99,75754.01,75892.01,
  75908.65,75934.82,75943.12,75845.99,75884.42,75899.99,75929.03,75894.01,75900.11,75841.95,75743.84,75743.26,
  75713.37,75606.95,74135.77,74514.01,74462.73,74434.01,74468.01,75200.03,75411.87,75043.94,74851.44,74894.00,
  75039.09,74955.20,75240.01,75101.98,74764.02,75189.83,75162.01,75248.13,75515.67,75401.22,75277.25,75004.00,
  75076.00,75106.01,74852.67,75003.54,74958.01,74932.01,74818.00,74653.90,74559.00,74361.01,74472.29,74554.46,
  74292.75,74136.00,74306.01,73966.76,73966.99,74017.17,73870.02,73896.09,74189.44,74343.99,74571.18,74440.00,
  74315.50,74232.21,74288.01,74176.01,74298.00,74144.39,74163.76,74125.12,74485.33,74578.01,74372.01,74528.36,
  74778.01,74797.66,74920.20,74760.61,74772.00,74632.00,74726.01,74580.01,74632.00,74742.01,74902.42,74890.01,
  75103.36,75420.61,75533.53,75111.01,74829.21,74928.00,75070.00,74900.01,74851.61,74645.46,74780.01,74774.01,
  74555.63,74591.58,74698.06,74650.00,74576.71,75046.01,74878.01,75005.41,74838.01,74775.41,74868.24,74874.19,
  75012.01,74840.00,75026.73,75084.01,75080.57,75281.99,75290.00,75150.30,75282.00,75210.68,75368.41,75300.00,
  75140.00,75044.01,75086.80,75209.08,75156.00,75033.99,75074.56,74983.27,74892.01,74832.33,74863.96,74770.02,
  74666.01,74424.01,74562.23,74614.00,74827.09,74706.02,74786.30,74856.00,74806.01,74900.79,74815.84,74646.01,
  74700.01,74710.00,74655.09,74678.01,74811.50,74911.99,74848.60,74794.01,74673.36,74573.40,74724.99,74335.59,
  74470.01,74423.13,74518.01,74404.00,74326.07,74189.99,74232.47,74367.00,74324.12,74370.52,74420.01,74365.97,
  74263.78,74216.05,74396.01,74387.73,74410.78,73897.71,73748.88,73948.75,73780.01,74314.64,74399.99,74469.99,
  74085.56,73007.51,73216.01,73333.02,73259.96,73156.81,72880.64,72999.70,73043.00,72980.01,73284.01,73192.00,
  73326.00,73556.10,73488.68,73361.29,73421.07,73380.01,73473.07,73546.00,73670.00,73684.00,73780.00,73938.16,
  73974.84,73870.00,73850.09,73927.10,73675.67,73750.01,73692.01,73674.01,73672.85,73831.17,73796.06,73672.00,
  73662.84,73583.36,73537.69,73393.00,73780.00,73857.29,73605.01,73444.31,73364.19,73736.00,73642.56,73826.00,
  73782.00,73755.86,73770.16,73717.43,73682.62,73799.54,73736.01,73745.53,73774.01,73854.42,73924.02,73852.89,
  73811.46,73659.97,73624.00,73596.99,73919.99,73866.11,74089.27,74122.00,73789.53,73796.01,73728.22,73666.01,
  73762.01,73638.01,73790.01,73735.02,74007.95,74018.30,74052.00,74044.01,74018.00,74027.65,73992.38,73958.01,
  73937.05,73972.46,73888.00,73980.01,73866.01,73759.77,73802.01,73678.01,73541.86,73658.88,73571.04,73658.01,
  73666.34,73930.01,73991.97,74192.95,74317.79,74206.61,74260.07,74349.32,74479.19,74589.39,74519.61,74429.75,
  74466.39,74544.00,74492.85,74263.15,74424.01,74470.39,74394.99,74567.77,74529.98,74498.01,74678.99,74709.84,
  74710.01,74478.91,74390.01,74468.01,74304.01,74090.74,73940.51,73509.77,73802.01,73914.39,74015.19,73883.65,
  74104.50,74118.01,74091.28,73846.01,73633.98,73728.44,73714.60,73826.78,73951.52,73879.34,73806.49,73721.35,
  73844.01,73776.01,73807.45,73788.01,73732.66,73724.07,73732.00,73585.57,73634.00,73585.56,73586.01,73680.00,
  73678.77,73567.03,73528.75,73528.75,73609.04,73561.00,73660.61,73615.16,73509.99,73530.53,73596.31,73326.04,
  73423.62,73416.01,73496.29,73426.34,73560.00,73508.00,73463.52,73418.01,73295.50,72953.12,72957.41,73084.16,
  72827.82,72893.39,72909.55,72449.92,72598.03,72590.57,72503.34,72434.09,71862.16,71626.99,71646.00,71412.01,
  71486.00,71433.21,71710.05,71994.66,71928.34,71522.98,71754.96,71711.32,72045.00,71719.85,71906.98,71950.20,
  71988.00,71800.00,71757.35,71645.00,71601.09,71570.01,71686.75,71585.93,71485.41,71515.26,71442.02,71494.09,
  71613.00,71590.81,71559.70,71443.30,71508.43,71427.07,71418.01,71491.87,71387.00,71287.07,71460.00,71300.00,
  71220.37,70956.01,71124.19,70917.23,71140.01,70972.00,70947.40,70609.75,70522.04,70191.30,70252.90,69794.08,
  69387.19,69109.72,68965.01,68844.21,68925.79,68634.76,68581.08,68748.01,68638.02,68622.90,68143.72,68333.35,
  68740.63,68918.01,69074.43,69152.74,68994.69,68829.62,68594.01,68776.78,68734.00,68780.91,68717.47,68810.76,
  68970.44,69040.15,69108.17,69416.57,69284.76,69319.99,69334.01,69315.19,69275.43,69337.00,69318.23,69463.10,
  69282.32,69302.01,69204.36,69224.01,69246.01,69817.50,69558.99,69348.91,69171.88,69150.48,69013.10,68719.91,
  68639.39,68191.20,68899.65,68579.83,68675.03,68687.58,68693.94,68731.62,68717.10,69072.01,68944.17,68850.99,
  68909.01,68846.83,68989.31,69008.19,69045.07,69039.62,69060.50,69029.08,68942.18,68918.00,68914.01,68600.01,
  68452.01,68155.52,68398.00,68137.21,68282.01,68428.00,68254.01,68000.00,68140.01,68174.01,68314.00,68323.11,
  68329.00,68318.01,68345.01,68230.77,68312.63,68389.33,68290.01,68184.01,67281.31,67478.41,67682.01,67529.70,
  67420.76,66881.96,66755.66,66610.35,66860.00,67085.31,67088.25,67213.88,67132.00,66907.71,67241.29,67298.00,
  67354.99,67314.03,67376.01,67411.00,67254.01,67041.00,67165.42,67279.91,67241.25,67128.01,66998.22,67190.45,
  67164.00,67166.56,67412.01,67250.01,67244.10,67297.90,67292.00,67257.09,67258.01,67232.05,67272.79,67192.69,
  67188.01,67130.00,66998.18,66796.01,66667.70,66763.99,66839.18,66445.46,66268.41,66032.01,65914.01,65618.11,
  65214.46,65730.54,65742.01,65305.15,65322.72,65352.48,65349.01,65182.20,65607.46,66013.86,65901.60,65887.23,
  65930.00,65786.01,65565.84,65557.91,65569.21,65844.58,65727.61,65557.37,65596.34,65438.52,64768.39,64289.34,
  64634.01,64856.64,64455.78,63990.01,64033.72,63888.18,63545.03,63753.07,63743.60,63636.50,64150.00,64416.12,
  63746.40,63804.25,63425.31,62888.58,62560.65,62103.69,62625.00,63854.98,64500.00,64832.01,64900.00,65203.20,
  65000.01,65157.72,64825.99,64914.33,64934.50,64834.72,64934.20,64923.11,64871.97,64834.81,64515.67,64252.28,
  64536.52,64529.33,64463.38,64442.16,64358.08,63901.26,64012.60,63891.75,64501.32,64741.76,65216.00,65914.41,
  65640.10,65465.48,65350.51,65629.14,65496.98,65568.10,65599.48,65319.01,65446.37,65514.01,65351.00,65352.00,
  65469.05,65495.99,65509.24,65550.01,65566.00,65504.00,65442.01,65304.01,64901.49,64634.13,64766.08,64685.33,
  64634.00,64701.14,64748.30,64614.43,64767.27,64743.79,64706.01,64728.32,64876.01,64604.01,64556.99,64555.25,
  64533.78,64626.77,64729.10,65065.23,64975.13,64990.99,64947.43,64702.01,64880.09,65038.00,65134.01,65007.31,
  65029.31,65034.00,65016.00,65181.79,65200.28,65149.06,65224.87,65055.47,65124.78,65328.68,65351.05,65070.69,
  64998.01,64762.90,64924.01,64894.01,64869.79,64785.98,64570.73,64961.71,65207.50,65149.82,65188.01,65180.01,
  65098.01,65040.01,65113.92,64952.01,65062.01,64869.39,64821.73,64635.33,64869.76,64725.22,64474.70,64314.94,
  64473.05,64595.63,64709.81,64496.57,64741.11,64945.63,64995.12,64721.83,64548.64,64588.45,64464.95,64202.66,
  64334.79,64419.68,64327.77,64437.86,64560.48,64541.63,64574.83,64615.08,64655.93,64598.56,64448.32,64048.53,
  63920.36,64345.59,64169.58,64137.51,64212.70,64360.09,64186.27,64499.49,64488.12,65291.38,65166.33,64361.06,
  64351.18,64445.14,64467.00,64350.77,64770.34,64626.40,64927.22,64954.30,64931.45,64993.18,64912.62,64927.81,
  64820.09,64950.05,65052.00,64854.02,64929.19,64820.04,65068.01,65032.01,65160.72,64978.01,65068.57,65046.30,
  65242.18,65313.00,65302.46,65454.59,65362.77,65528.19,65319.65,65295.09,65198.96,64886.23,64882.87,64680.89,
  64615.74,64602.09,64632.25,64709.01,64603.21,64890.59,64746.72,64610.20,64403.97,64516.80,64503.63,64661.92,
  65010.58,65044.85,65056.52,64963.48,64979.20,65042.94,65046.17,64834.38,64989.41,64904.05,64814.01,64746.60,
  64596.32,64454.11,64555.58,64620.52,64709.01,64613.23,64740.14,64615.75,64507.18,64426.25,64339.20,64253.29,
  64382.39,64446.00,64365.48,64327.03,64263.39,64265.95,64116.52,64366.31,64427.18,64897.24,64995.54,64830.67,
  64982.03,64958.01,65064.00,65068.99,65058.01,64971.99,65144.87,64998.04,64924.25,65137.96,65018.01,64630.00,
  65017.71,64193.92,64115.09,64214.57,63905.56,63857.92,63747.09,63864.05,63792.16,63805.30,63827.64,63693.69,
  63965.17,63735.88,63774.53,63873.99,63742.68,63796.52,63753.75,63816.51,63998.04,64012.81,63997.13,64078.17,
  64429.08,64386.57,64358.42,64461.43,64629.69,64814.92,64731.92,65159.26,64988.24,64999.31,64947.35,64852.81,
  64762.64,64717.27,64790.78,64631.75,64595.68,64462.35,64303.68,64401.31,64577.05,64322.70,64325.49,64494.80,
  64466.22,64519.45,64457.96,64403.15,64574.89,64360.00,64425.17,64604.00,64719.59,64710.01,64680.15,64709.99,
  64684.01,64655.96,64608.01,64782.01,64739.51,64592.31,64884.01,64616.01,64758.01,64734.17,64685.33,64708.87,
  64695.23,64654.00,64650.84,64598.97,64347.98,64316.96,64373.18,64177.51,64155.95,64206.25,64231.52,64258.48,
  64236.65,64062.20,64088.45,64095.54,64075.40,64023.15,63944.13,63927.77,64000.01,63323.16,63675.47,63633.35,
  63584.38,63286.00,63122.53,62792.50,62548.01,62429.04,62760.01,62668.00,63349.88,63200.02,63109.73,63163.32,
  63143.41,63260.79,63168.31,62852.00,62858.01,62738.04,62747.22,62774.00,62571.26,62548.01,62628.01,62472.17,
  62442.89,62335.27,62352.30,62385.19,62521.45,62510.00,62254.71,62605.52,62780.00,63074.00,63068.22,62808.01,
  62884.70,63168.01,63188.00,63146.14,62674.00,62790.01,62854.01,62888.01,62748.01,62632.01,62596.11,62478.00,
  62945.93,63012.01,63205.64,63349.24,63347.38,63523.44,63584.71,63450.35,63409.51,63346.23,63359.28,63470.92,
  63524.59,63534.05,63752.34,63623.96,63581.29,63621.26,63737.63,63794.88,63696.34,63593.80,63735.83,63774.67,
  63692.32,63869.89,63857.89,63797.26,63825.93,63882.90,63794.14,63768.42,63891.89,63965.84,63947.59,63810.77,
  63738.01,63795.43,63878.21,63786.73,63706.00,63734.00,64038.01,63943.13,63935.76,63954.93,63558.01,63547.40,
  63392.48,62879.40,63103.30,63149.62,63094.89,63185.76,62778.08,62418.01,63028.21,62914.01,62748.96,62724.40,
  63275.64,63035.84,62885.68,62720.01,62825.62,62598.72,62372.01,62225.41,61897.91,62124.01,62128.57,61997.35,
  61529.12,61682.00,61542.01,61840.01,62169.44,62234.98,62173.55,62040.01,61968.01,62048.00,61986.73,62044.00,
  62076.00,62125.73,62149.99,62346.01,62322.00,62032.01,61579.09,61540.96,61452.00,61702.01,62271.03,61972.01,
  62108.00,62160.01,62156.32,61833.17,61630.59,61539.76,61517.72,61642.26,61689.01,61701.88,61916.01,61862.00,
  61806.98,61799.50,62056.01,61980.00,61658.18,61738.24,61858.96,61870.00,61985.74,61940.76,61833.19,61775.88,
  61686.41,61651.94,61643.10,61804.79,61958.51,62272.74,62050.01,61817.48,61872.21,61784.10,61808.00,61421.10,
  61664.72,61607.20,61565.58,61543.05,61503.83,61484.50,61882.00,61922.03,62108.37,61461.07,61770.01,60921.26,
  60398.80,59918.79,59475.47,59708.41,59213.00,59500.00,59546.51,59252.22,59273.63,59049.25,59164.35,58918.22,
  59006.81,58733.78,58418.01,58136.46,58175.28,58836.65,58558.66,58427.57,58758.29,58472.89,58467.51,58358.29,
  58674.09,59346.49,59012.81,59207.48,59123.62,59226.27,59170.56,59151.59,58986.08,58994.32,58951.51,59003.00,
  59064.01,59082.08,59036.76,59178.72,58988.14,58992.00,59030.85,59021.62,58906.13,58621.14,58589.22,58487.80,
  58254.80,56774.90,56740.43,55931.74,55762.45,55962.82,56300.89,56320.00,56147.46,55841.58,55792.83,55728.59,
  56109.99,57194.94,58066.71,58172.54,58153.26,58100.00,57997.00,57795.61,57688.94,57849.63,57805.52,57902.58,
  58040.00,57994.25,58029.60,57967.04,58096.92,57883.84,57932.98,57960.06,57954.04,58158.01,58206.10,58288.80,
  58470.00,58968.20,58865.52,59292.41,59612.37,60421.65,60558.41,60280.49,60345.51,60310.76,60339.99,60330.01,
  59989.88,60135.85,59943.70,59915.92,60044.08,59994.01,60057.11,60250.31,60306.17,60132.88,60083.00,60089.99,
  60212.59,60171.38,60165.07,60325.64,60311.60,60414.46,60364.02,60358.45,60468.50,60440.69,60460.16,60504.10,
  60460.67,60430.00,60479.08,60314.06,60332.55,60196.32,60149.57,60287.73,60240.01,60232.83,60215.77,60309.06,
  60301.03,60284.72,60210.06,60207.01,60126.36,60086.91,60112.92,60041.03,59848.02,59636.58,59498.58,59315.88,
  59379.22,59230.01,59359.98,59452.01,59262.63,59312.57,59313.42,58978.30,59010.62,58817.83,58924.26,59093.95,
  59043.28,59172.57,59160.01,59175.36,59111.72,59054.13,59170.02,59366.94,59767.15,59791.53,59800.04,59705.57,
  59955.84,60231.71,61119.99,61019.34,60890.72,60758.22,60876.22,60982.81,61000.01,61005.03,61062.74,61233.69,
  60635.43,60750.00,60852.29,60806.95,60718.38,60708.85,60739.82,60743.93,60636.31,60985.51,60934.91,60895.87,
  60932.69,60764.85,60894.91,61080.95,61223.51,61340.01,61252.48,60789.80,60867.83,60914.65,60827.15,60725.22,
  60678.76,60720.15,60763.83,60731.75,60781.99,60746.58,60737.12,60714.84,60626.00,60636.95,60916.85,60961.38,
  60982.00,61058.05,60953.87,60922.02,60796.60,60839.64,61115.08,61001.90,61053.17,61296.01,61271.08,61256.00,
  61211.43,61158.00,61351.33,61100.48,61088.00,61022.01,60873.20,60850.77,60740.86,60552.13,60615.78,61159.30,
  61437.73,61295.91,61285.93,61384.81,61302.01,61156.01,61240.01,61194.01,61476.01,61717.37,61685.44,61777.12,
  61571.85,61530.01,61474.00,61535.49,61484.45,61500.01,61459.50,61265.42,61288.48,61526.71,61518.13,61727.43,
  61683.39,61496.95,61442.16,61390.00,61402.00,61322.01,61430.91,61302.48,61416.63,61526.00,61426.01,61345.00,
  61355.43,61248.97,61328.67,61289.16,61343.21,61295.81,63840.95,63503.50,64281.11,63338.11,62895.36,63069.38,
  63393.37,63015.46,62897.79,62764.65,62730.70,62190.00,62250.41,62041.21,61747.20,61424.51,61674.18,61586.33,
  61558.98,61322.89,61375.96,61573.42,61448.14,61034.66,61257.77,61329.05,61203.60,61279.91,61239.00,61376.74,
  61428.60,61261.77,61334.59,61255.64,61225.42,61148.20,61251.70,61463.27,61558.02,61175.17,61270.93,61236.55,
  61235.02,61323.19,61333.77,61548.35,61560.87,61476.26,61090.84,60997.39,60654.82,60335.30,60074.90,59632.41,
  60209.50,60268.00,60338.34,60408.90,60538.00,60537.51,60379.66,60583.29,60662.37,60733.03,60628.99,60490.55,
  60436.01,60482.00,60476.23,60411.94,60394.99,60464.00,60436.01,60254.01,60108.75,60376.06,60252.26,59876.79,
  59967.13,60178.96,59990.01,60000.02,59890.00,59706.52,59787.37,59672.80,59842.01,59988.63,60424.37,60242.47,
  60253.27,60550.23,60484.95,59960.00,60128.78,60169.75,60014.60,60326.58,60428.38,60473.54,60440.00,59981.54,
  59883.11,59700.00,59721.61,59552.02,59618.95,59567.31,59417.25,59878.59,59911.28,60050.01,60108.01,60136.01,
  60117.12,59934.00,59875.01,59962.01,59876.01,59785.55,59679.18,59737.87,59551.41,59618.56,59781.39,59728.29,
  59931.54,59857.50,59893.62,59954.65,60005.93,60048.25,59986.01,60042.67,60037.17,59821.05,59832.00,59556.00,
  59522.88,59619.67,59661.76,59724.00,59449.68,59336.73,59272.01,59213.78,59168.29,59180.00,59239.64,59494.10,
  59456.12,59476.58,59421.85,59300.25,59278.01,59065.90,59222.54,59142.22,59120.01,59022.00,59157.43,59316.01,
  59040.00,59190.19,59236.00,59249.82,59062.00,58800.26,58738.33,58930.00,59049.03,59278.20,59432.28,59077.63,
  58937.87,58895.81,59086.00,58976.81,58904.26,58947.71,58900.00,58791.19,58649.32,58600.00,58640.34,58566.01,
  58685.10,58700.35,58749.22,58760.01,58858.00,58298.09,58080.77,58352.38,58184.69,57386.85,58237.93,58010.01,
  57992.01,58203.99,58344.01,58645.17,58690.29,58144.77,58604.64,59255.27,59153.99,59744.51,59603.25,59734.01,
  59688.83,59658.00,59728.01,59915.24,60220.68,59932.00,59879.23,60016.00,59948.01,59950.00,60267.50,60235.71,
  60335.29,60306.73,60237.86,60114.01,60112.00,60176.15,60116.75,60246.17,60182.96,60382.01,60458.01,60962.91,
  60818.50,60641.73,60519.52,60790.01,60782.00,60782.44,60873.72,60846.87,60966.54,61028.37,60716.01,60774.02,
  60724.01,60726.07,60779.98,61000.00,61039.35,61007.94,60971.47,60902.70,61000.01,60893.55,60819.55,60542.91,
  60594.18,60520.92,60556.88,60477.52,60576.56,60636.02,60521.78,60604.56,60697.09,60758.01,60900.92,60943.92,
  60752.44,60949.89,60936.26,60961.99,60823.23,60538.70,60518.01,60608.78,60650.01,60742.89,60714.01,60674.31,
  60643.04,60920.79,60825.37,60818.73,60866.93,60901.76,60876.81,60856.01,60754.00,60757.36,60734.89,60238.63,
  60323.92,60448.70,60618.79,60577.24,60434.04,60552.22,60522.91,60562.26,60520.00,60449.59,60529.99,60508.01,
  60722.96,60651.79,60480.01,60540.00,60627.57,60666.00,60718.59,60738.64,60728.00,60793.65,60766.00,60815.30,
  60911.15,60896.77,60820.77,60567.99,60608.79,60649.54,60548.01,60465.10,60460.01,60494.01,60577.18,60545.51,
  60551.76,60732.99,60696.01,60803.60,60796.00,60702.78,60733.31,61267.16,61526.34,61503.65,61319.44,61558.73,
  61602.13,61461.04,61411.00,61496.50,61475.52,61528.31,61419.47,61642.25,61758.08,61752.94,61777.36,61923.68,
  61725.91,61692.15,61711.47,61796.57,61845.19,61523.99,61673.45,61884.20,61844.51,61789.62,61729.65,61688.52,
  61733.02,61706.33,61630.00,61670.34,61715.31,61633.38,61666.22,61641.00,61676.64,61660.63,61662.57,61631.82,
  61586.01,61547.01,61636.01,61502.01,61446.79,61420.01,61460.10,61480.00,61419.58,60224.43,59217.01,59665.66,
  59822.51,60168.67,60116.98,60025.56,60048.00,60298.01,59958.00,59976.01,59679.79,59596.10,59928.00,59921.02,
  59838.01,59807.80,59913.06,59846.15,59968.95,60025.98,59910.33,59779.26,59804.29,59831.05,59799.09,59852.03,
  59827.75,59824.81,59798.41,59680.38,59759.55,59763.22,59737.25,59824.01,59845.18,59860.94,59923.10,59983.05,
  59983.14,59987.37,59897.25,60072.43,60115.89,60184.00,60186.64,60240.01,60143.64,59990.01,59968.19,59993.51,
  59913.71,59979.29,60029.20,60046.72,60036.49,60024.24,59997.06,59781.93,59827.74,59730.04,59738.41,59772.48,
  59855.94,59882.08,59749.23,59710.79,59708.76,59754.06,59832.00,59694.74,59670.01,59610.16,59572.34,59610.92,
  59643.72,59546.35,59588.29,59437.04,59335.68,59244.44,59250.59,59262.86,59255.79,59167.34,59238.30,59300.99,
  59275.38,59227.36,59204.37,59234.99,59226.02,59038.80,59102.18,59158.48,59306.38,59305.92,59320.29,59371.14,
  59311.98,59311.98,59496.72,59500.59,59453.21,59477.44,59588.28,59625.12,59507.25,59453.20,59405.18,59428.64,
  59401.34,59474.14,59483.91,59313.93,59324.25,59328.57,59342.67,59326.40,59312.22,59244.44,59312.02,59314.58,
  59310.00,59176.90,59299.69,59313.47,59350.01,59367.24,59417.50,59418.50,59385.73,59370.10,59373.34,59285.67,
  59202.50,59190.07,59242.14,59205.32,59171.72,59227.57,59247.65,59318.13,59300.03,59336.54,59352.01,59410.22,
  59342.68,59269.00,59293.03,59305.85,59324.06,59285.12,59332.37,59410.23,59444.59,59527.48,59576.82,59504.01,
  59533.66,59508.01,59470.09,59512.06,59574.49,59520.01,59381.12,59321.71,58834.56,58797.44,58728.64,58775.23,
  58726.00,58600.01,58644.56,58627.66,58449.03,58390.72,58513.88,58687.68,58813.90,59010.00,59092.23,59032.54,
  58885.46,58831.69,58962.70,58894.06,59802.89,59569.78,59678.33,59596.02,59672.19,59986.99,59929.05,59872.16,
  59948.11,60015.32,59984.30,59885.57,60062.96,60014.26,60114.94,60125.12,59878.06,59944.32,60066.54,60205.30,
  60753.81,60640.40,60635.26,60612.38,60390.48,60407.52,60459.82,60319.63,60320.87,60235.57,60239.98,59975.33,
  59715.89,59339.54,59505.86,59318.01,59490.00,59337.27,59400.00,58970.66,59337.90,59915.74,60013.02,60059.29,
  60022.63,60057.37,60189.24,60261.22,60030.86,59883.72,59922.01,59958.11,60101.10,60402.81,60419.49,60505.52,
  60295.81,60411.95,60437.61,60377.00,60256.83,60323.91,60337.46,60396.76,60268.30,60155.10,60106.86,60042.77,
  60085.29,60096.00,60078.31,60032.79,59893.21,59644.62,59702.45,59641.39,59508.96,59529.62,59558.21,59302.96,
  59339.76,59286.08,59271.31,59522.52,59635.66,59656.86,59700.00,59699.99,59676.25,59642.46,59384.77,59329.16,
  59430.41,59412.88,59613.99,59660.00,59686.75,59303.90,59170.56,58981.84,59096.00,59422.70,59101.95,58875.54,
  58664.71,58905.92,58894.67,59165.12,58837.41,58751.48,58946.70,59105.20,58982.88,59042.50,58918.01,58565.13,
  58440.90,58433.10,58290.62,58325.13,58198.38,58148.00,58104.01,58030.01,57888.80,58293.83,58315.52,58772.53,
  58688.23,58883.66,59011.62,59130.03,58930.94,58988.30,59329.89,59653.68,59600.82,59769.99,59612.76,59547.38,
  59298.46,59450.18,59529.63,59537.74,59315.78,59446.34,59397.46,59691.34,60390.70,60290.25,60229.07,60325.57,
  60397.61,60558.99,60567.19,60536.72,60560.99,60462.92,60551.45,60565.52,60513.03,60608.64,60451.33,60363.38,
  60349.69,60331.81,60585.40,60640.33,60575.08,60654.55,60697.85,60615.00,60631.98,60835.49,60901.61,60922.04,
  60985.44,61175.01,60953.91,61052.94,61079.25,61292.64,61300.59,61303.66,61316.53,61326.97,61222.53,61299.74,
  61208.03,61239.86,61210.64,61061.60,60906.49,60676.06,60650.00,60522.45,60462.22,60590.00,61091.39,60583.24,
  60933.88,60883.13,61035.67,60916.61,60734.01,60700.08,60716.98,60786.00,60664.15,60733.25,60511.83,60422.22,
  60509.49,60812.67,60768.47,60830.49,60781.69,60755.90,60660.90,60518.01,60576.01,60574.01,60490.00,60299.42,
  60360.46,60328.26,60396.37,60316.54,60289.93,59680.31,59870.81,59766.15,59681.34,59581.40,59696.32,59813.87,
  59735.19,59778.53,59864.79,59684.01,59772.01,59777.92,59711.38,59718.99,59710.00,60019.17,59792.58,59783.83,
  59748.09,59779.05,59860.18,60002.67,60096.00,60244.11,60152.90,60113.04,60205.88,60055.86,59921.15,59832.56,
  59905.93,59939.00,59891.86,59781.89,59860.25,60007.54,60190.00,60372.80,60315.03,60215.90,60082.30,59964.67,
  59839.70,59698.45,59709.73,59640.01,59655.41,59618.71,59639.80,59790.02,59857.22,59885.76,60026.04,60058.26,
  59958.91,60030.13,60023.54,59900.01,59914.00,59921.65,59846.77,59365.63,59475.50,59548.05,59607.53,59331.53,
  59479.12,59381.12,59707.26,59727.79,59605.99,59782.00,59756.72,59430.41,59474.84,59515.72,59565.89,59465.99,
  59436.54,59473.61,59406.87,59709.97,59772.00,59781.98,59804.01,59758.48,59765.96,59678.00,59657.89,59535.03,
  59488.67,59208.18,59171.35,59410.84,59271.38,59279.19,59208.87,59035.51,59011.87,59039.04,58934.83,59053.35,
  59200.02,59246.22,59261.05,59167.28,59366.00,59550.30,59526.10,59507.00,59406.50,59357.37,59312.85,59395.53,
  59337.62,59363.20,59379.71,59294.83,59200.59,58894.01,58704.01,58632.69,57539.71,57462.35,56836.31,56469.51,
  57369.63,57185.58,56997.31,56693.04,56309.19,56267.73,56173.55,56184.38,56120.08,56259.93,55902.53,55940.77,
  55401.89,53934.74,53039.40,53842.14,53558.09,53023.91,52929.20,52989.68,52981.18,52933.21,52510.76,51331.26,
  51856.72,51638.83,51433.95,52277.11,51891.49,52211.23,52483.30,53165.33,52880.79,52815.87,52815.02,52984.01,
  53823.37,54341.69,54682.14,54354.44,54391.33,54418.03,54060.16,53780.02,53445.00,53178.77,52810.87,52121.10,
  51860.76,52164.85,51855.73,51684.16,51416.48,51766.65,51356.43,53390.95,52416.24,51951.57,52554.01,52131.60,
  54121.13,53865.48,53746.40,53834.58,54290.87,53972.63,53725.57,53591.28,52818.86,53056.16,52853.16,52617.53,
  53357.52,53153.64,52879.80,53321.01,53098.00,52900.06,52542.89,52358.70,52241.91,51851.03,52014.36,52386.36,
  52578.61,52439.20,52050.00,51859.08,52104.62,51884.04,51668.59,51450.74,51765.54,51807.62,51530.32,52027.88,
  51892.73,52542.92,51482.08,51068.86,51400.45,51160.87,50624.86,50580.89,50183.12,50750.55,51176.17,50974.38,
  50872.26,50785.95,50492.42,50416.96,51713.15,51653.18,51259.23,51302.22,51017.73,51269.89,51118.59,51335.71,
  52324.41,52440.04,51984.19,51889.76,52116.61,52509.67,51889.41,51913.26,51849.31,51321.09,51492.97,51231.75,
  50896.04,51143.19,51145.50,51370.96,51036.49,50634.73,50698.72,50732.23,50554.06,50371.01,50184.04,49794.26,
  49748.56,49608.80,49005.20,49668.80,49479.08,49169.03,48786.33,48488.00,47765.79,48116.01,48791.59,48400.19,
  48023.30,48209.22,48077.12,48393.15,48151.57,47423.03,46018.56,43862.07,44850.00,45844.20,45500.00,44764.53,
  45235.54,44569.53,44009.06,44545.38,44138.64,43758.11,43370.26,44799.35,44164.80,43474.69,44018.02,44103.17,
  44427.37,44163.94,44132.06,44753.63,44864.21,44644.38,44568.60,44740.80,45077.60,44477.39,44308.35,44739.57,
  44809.79,44626.95,44961.03,44884.57,45118.56,44925.73,44838.61,44965.67,45080.10,45228.11,45195.67,45025.19,
  44577.53,44536.01,44347.66,44772.22,43665.26,44409.00,44121.71,44092.34,43957.85,43802.01,43469.83,42743.20,
  42102.13,42543.01,41328.11,41701.61,41935.43,42304.94,42256.06,43089.76,43571.40,43004.79,42951.21,42439.28,
  42956.77,42804.42,42266.05,42296.50,42443.33,42814.43,43361.30,43098.01,44391.97,44750.39,44411.25,44300.18,
  44031.74,43445.77,43581.07,43413.91,43241.44,42921.15,43205.80,43341.04,
`;
function builtinCloses() {
  const values = [];
  for (const chunk of CLOSES.split(",")) {
    const text = chunk.trim();
    if (text === "") continue;
    const value = Number(text);
    if (!Number.isFinite(value) || value <= 0) {
      throw new Error("\u041F\u043E\u0432\u0440\u0435\u0436\u0434\u0451\u043D\u043D\u044B\u0435 \u0432\u0441\u0442\u0440\u043E\u0435\u043D\u043D\u044B\u0435 \u0434\u0430\u043D\u043D\u044B\u0435: " + text.slice(0, 16));
    }
    values.push(value);
  }
  return values;
}

// src/candles.ts
var TIMEFRAMES = [
  { id: "15m", label: "15 \u043C\u0438\u043D", minutes: 15 },
  { id: "1h", label: "1 \u0447\u0430\u0441", minutes: 60 },
  { id: "4h", label: "4 \u0447\u0430\u0441\u0430", minutes: 240 },
  { id: "1d", label: "1 \u0434\u0435\u043D\u044C", minutes: 1440 }
];
var DEFAULT_TIMEFRAME = "15m";
var DEPTHS = [96, 192, 384];
var DEFAULT_DEPTH = 96;
function timeframeById(raw2) {
  const found = TIMEFRAMES.find((frame) => frame.id === raw2);
  return found ?? TIMEFRAMES[0];
}
function parseDepth(raw2) {
  const value = Number(raw2);
  return DEPTHS.includes(value) ? value : DEFAULT_DEPTH;
}
function aggregate(bars, minutes) {
  if (bars.length === 0) return [];
  if (!(minutes > 0)) return bars.slice();
  const bucketMs = minutes * 6e4;
  const sorted = bars.slice().sort((a, b) => a.openTime - b.openTime);
  const out = [];
  let openTime = Number.NaN;
  let open = 0;
  let high = 0;
  let low = 0;
  let close = 0;
  let started = false;
  for (const bar of sorted) {
    const key = Math.floor(bar.openTime / bucketMs) * bucketMs;
    if (!started || key !== openTime) {
      if (started) out.push({ openTime, open, high, low, close });
      openTime = key;
      open = bar.open;
      high = bar.high;
      low = bar.low;
      close = bar.close;
      started = true;
      continue;
    }
    if (bar.high > high) high = bar.high;
    if (bar.low < low) low = bar.low;
    close = bar.close;
  }
  if (started) out.push({ openTime, open, high, low, close });
  return out;
}
function syntheticCandles(closes, times, intervalMinutes) {
  const step = Math.max(1, intervalMinutes) * 6e4;
  const timed = times !== null && times.length === closes.length;
  const out = [];
  for (let index = 0; index < closes.length; index++) {
    const close = closes[index] ?? 0;
    const previous = index > 0 ? closes[index - 1] ?? close : close;
    out.push({
      openTime: timed ? times[index] ?? index * step : index * step,
      open: previous,
      high: Math.max(previous, close),
      low: Math.min(previous, close),
      close
    });
  }
  return out;
}
function chartWindow(base, timeframeMinutes, depth) {
  const aggregated = aggregate(base, timeframeMinutes);
  const take = Math.max(1, Math.floor(depth));
  return aggregated.length <= take ? aggregated : aggregated.slice(aggregated.length - take);
}
function intervalLabel(minutes) {
  if (minutes >= 1440 && minutes % 1440 === 0) {
    const days = minutes / 1440;
    return days === 1 ? "1 \u0434\u0435\u043D\u044C" : `${days} \u0434\u043D.`;
  }
  if (minutes >= 60 && minutes % 60 === 0) {
    const hours = minutes / 60;
    return hours === 1 ? "1 \u0447\u0430\u0441" : `${hours} \u0447`;
  }
  return `${minutes} \u043C\u0438\u043D`;
}

// src/dataset.ts
var MIN_BARS = 1200;
var MAX_BARS = 6e4;
var MAX_UPLOAD_BYTES = 8 * 1024 * 1024;
function toNumber(raw2) {
  const text = raw2.trim().replace(/\s+/g, "").replace(/\u00a0/g, "");
  if (text === "") return Number.NaN;
  return Number(text.includes(",") && !text.includes(".") ? text.replace(",", ".") : text);
}
function detectSeparator(firstLine) {
  const semicolons = (firstLine.match(/;/g) ?? []).length;
  const commas = (firstLine.match(/,/g) ?? []).length;
  const tabs = (firstLine.match(/\t/g) ?? []).length;
  if (tabs > commas && tabs > semicolons) return "	";
  return semicolons > commas ? ";" : ",";
}
function looksNumeric(token) {
  return /^[-+]?\d/.test(token.trim());
}
function parseTime(raw2) {
  const text = raw2.trim().replace(/^"|"$/g, "");
  if (text === "") return null;
  if (/^\d+$/.test(text)) {
    const value = Number(text);
    if (!Number.isFinite(value)) return null;
    if (text.length >= 12) return value;
    if (text.length === 10) return value * 1e3;
    return null;
  }
  const parsed = Date.parse(text);
  return Number.isFinite(parsed) ? parsed : null;
}
function indexOfName(names, variants) {
  const found = names.findIndex((name) => variants.includes(name));
  return found >= 0 ? found : null;
}
function resolveColumns(header) {
  const names = header.map((cell) => cell.trim().toLowerCase().replace(/^"|"$/g, ""));
  const closeIndex = names.findIndex(
    (name) => ["close", "closing", "close_price", "c", "\u0446\u0435\u043D\u0430", "\u0437\u0430\u043A\u0440\u044B\u0442\u0438\u0435"].includes(name)
  );
  if (closeIndex < 0) return null;
  return {
    close: closeIndex,
    time: indexOfName(names, ["time", "open_time", "open time", "timestamp", "date", "datetime", "\u0434\u0430\u0442\u0430", "\u0432\u0440\u0435\u043C\u044F", "ts"]),
    open: indexOfName(names, ["open", "opening", "open_price", "o", "\u043E\u0442\u043A\u0440\u044B\u0442\u0438\u0435"]),
    high: indexOfName(names, ["high", "max", "h", "\u043C\u0430\u043A\u0441\u0438\u043C\u0443\u043C"]),
    low: indexOfName(names, ["low", "min", "l", "\u043C\u0438\u043D\u0438\u043C\u0443\u043C"])
  };
}
function parseDataset(text, filename, uploadedAt) {
  const cleaned = text.replace(/^\uFEFF/, "").replace(/\r\n?/g, "\n");
  const lines = cleaned.split("\n").map((line) => line.trim()).filter((line) => line !== "" && !line.startsWith("#"));
  if (lines.length < 2) return { ok: false, error: "\u0412 \u0444\u0430\u0439\u043B\u0435 \u043D\u0435\u0442 \u0441\u0442\u0440\u043E\u043A \u0441 \u0434\u0430\u043D\u043D\u044B\u043C\u0438." };
  const first = lines[0] ?? "";
  const separator = detectSeparator(first);
  const firstCells = first.split(separator);
  const hasHeader = firstCells.some((cell) => !looksNumeric(cell) && cell.trim() !== "");
  const header = hasHeader ? resolveColumns(firstCells) : null;
  const rows = hasHeader ? lines.slice(1) : lines;
  const closes = [];
  const times = [];
  const candles = [];
  let skipped = 0;
  const fullOhlc = header !== null && header.open !== null && header.high !== null && header.low !== null;
  for (const line of rows) {
    const cells = line.split(separator);
    let closeValue;
    let timeValue = null;
    let openValue = Number.NaN;
    let highValue = Number.NaN;
    let lowValue = Number.NaN;
    if (header) {
      closeValue = toNumber(cells[header.close] ?? "");
      if (header.time !== null && cells[header.time] !== void 0) {
        timeValue = parseTime(cells[header.time] ?? "");
      }
      if (fullOhlc && header.open !== null && header.high !== null && header.low !== null) {
        openValue = toNumber(cells[header.open] ?? "");
        highValue = toNumber(cells[header.high] ?? "");
        lowValue = toNumber(cells[header.low] ?? "");
      }
    } else if (cells.length === 1) {
      closeValue = toNumber(cells[0] ?? "");
    } else if (cells.length >= 5) {
      closeValue = toNumber(cells[4] ?? "");
      timeValue = parseTime(cells[0] ?? "");
      openValue = toNumber(cells[1] ?? "");
      highValue = toNumber(cells[2] ?? "");
      lowValue = toNumber(cells[3] ?? "");
    } else {
      closeValue = toNumber(cells[cells.length - 1] ?? "");
      if (cells.length === 2) timeValue = parseTime(cells[0] ?? "");
    }
    if (!Number.isFinite(closeValue) || closeValue <= 0) {
      skipped += 1;
      continue;
    }
    closes.push(closeValue);
    times.push(timeValue ?? Number.NaN);
    const ohlcOk = Number.isFinite(openValue) && Number.isFinite(highValue) && Number.isFinite(lowValue) && openValue > 0 && highValue > 0 && lowValue > 0 && highValue >= Math.min(openValue, closeValue) && lowValue <= Math.max(openValue, closeValue);
    if (ohlcOk) {
      candles.push({
        openTime: Number.isFinite(timeValue) ? timeValue : null,
        open: openValue,
        high: highValue,
        low: lowValue,
        close: closeValue
      });
    } else {
      candles.push({ openTime: Number.isFinite(timeValue) ? timeValue : null, open: Number.NaN, high: Number.NaN, low: Number.NaN, close: closeValue });
    }
  }
  if (closes.length < MIN_BARS) {
    return {
      ok: false,
      error: `\u041D\u0443\u0436\u043D\u043E \u043D\u0435 \u043C\u0435\u043D\u044C\u0448\u0435 ${MIN_BARS} \u043D\u0430\u0431\u043B\u044E\u0434\u0435\u043D\u0438\u0439, \u0432 \u0444\u0430\u0439\u043B\u0435 \u043F\u0440\u0438\u0433\u043E\u0434\u043D\u044B\u0445 ${closes.length}. \u0414\u043B\u044F \u043E\u0446\u0435\u043D\u043A\u0438 \u0445\u0432\u043E\u0441\u0442\u043E\u0432 \u044D\u0442\u043E\u0433\u043E \u043C\u0430\u043B\u043E.`
    };
  }
  if (closes.length > MAX_BARS) {
    return {
      ok: false,
      error: `\u0421\u043B\u0438\u0448\u043A\u043E\u043C \u0434\u043B\u0438\u043D\u043D\u044B\u0439 \u0440\u044F\u0434: ${closes.length} \u043D\u0430\u0431\u043B\u044E\u0434\u0435\u043D\u0438\u0439 \u0431\u043E\u043B\u044C\u0448\u0435 \u043F\u0440\u0435\u0434\u0435\u043B\u0430 ${MAX_BARS}. \u041E\u0431\u0440\u0435\u0436\u044C\u0442\u0435 \u0444\u0430\u0439\u043B.`
    };
  }
  const timed = times.every((value) => Number.isFinite(value));
  let order2 = null;
  if (timed) {
    order2 = times.map((_, index) => index);
    order2.sort((a, b) => (times[a] ?? 0) - (times[b] ?? 0));
  }
  const orderedCloses = order2 ? order2.map((index) => closes[index] ?? 0) : closes.slice();
  const orderedTimes = order2 ? order2.map((index) => times[index] ?? 0) : null;
  const orderedCandles = order2 ? order2.map((index) => candles[index]) : candles.slice();
  const realOhlc = orderedCandles.length === orderedCloses.length && orderedCandles.every((candle) => candle !== void 0 && Number.isFinite(candle.open));
  let gaps = 0;
  let intervalMinutes = 15;
  let firstAt = null;
  let lastAt = null;
  if (orderedTimes) {
    firstAt = orderedTimes[0] ?? null;
    lastAt = orderedTimes[orderedTimes.length - 1] ?? null;
    const diffs = [];
    for (let i = 1; i < orderedTimes.length; i++) {
      const diff = (orderedTimes[i] ?? 0) - (orderedTimes[i - 1] ?? 0);
      if (diff > 0) diffs.push(diff);
    }
    if (diffs.length > 0) {
      const sorted = diffs.slice().sort((a, b) => a - b);
      const median = sorted[Math.floor(sorted.length / 2)] ?? 9e5;
      intervalMinutes = Math.max(1, Math.round(median / 6e4));
      gaps = diffs.filter((diff) => Math.abs(diff - median) > median * 0.25).length;
    }
  }
  return {
    ok: true,
    dataset: {
      kind: "uploaded",
      label: filename,
      source: `\u0417\u0430\u0433\u0440\u0443\u0436\u0435\u043D\u043D\u044B\u0439 \u0444\u0430\u0439\u043B \xAB${filename}\xBB`,
      symbol: "BTCUSDT",
      intervalMinutes,
      firstAt,
      lastAt,
      closes: orderedCloses,
      times: orderedTimes,
      gaps,
      filename,
      uploadedAt,
      venue: null,
      candles: realOhlc ? orderedCandles : null
    }
  };
}

// src/market.ts
function bodyBar(openTime, previousClose, close) {
  const open = previousClose > 0 ? previousClose : close;
  return {
    openTime,
    open,
    high: Math.max(open, close),
    low: Math.min(open, close),
    close
  };
}
function finite(value) {
  const number = Number(value);
  return Number.isFinite(number) && number > 0 ? number : null;
}
function okxBase() {
  const configured = process.env.APP_OKX_BASE?.trim();
  return configured && /^https?:\/\//.test(configured) ? configured.replace(/\/$/, "") : "https://www.okx.com";
}
var OKX = {
  id: "okx-spot",
  label: "OKX BTC-USDT, 15m",
  symbol: "BTC-USDT",
  instId: "BTC-USDT",
  intervalMinutes: 15,
  pageLimit: 300,
  historyUrl: `${okxBase()}/api/v5/market/history-candles`
};
function asRecord(value) {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return null;
  return value;
}
function parseOkxCandles(payload) {
  const body = asRecord(payload);
  if (!body) return { ok: false, error: "\u041E\u0442\u0432\u0435\u0442 \u0431\u0438\u0440\u0436\u0438 \u2014 \u043D\u0435 \u043E\u0431\u044A\u0435\u043A\u0442 JSON." };
  const code = body["code"];
  if (code !== "0" && code !== 0) {
    const message = typeof body["msg"] === "string" && body["msg"] !== "" ? body["msg"] : "\u0431\u0435\u0437 \u043E\u043F\u0438\u0441\u0430\u043D\u0438\u044F";
    return { ok: false, error: `\u0411\u0438\u0440\u0436\u0430 \u043E\u0442\u0432\u0435\u0442\u0438\u043B\u0430 \u043A\u043E\u0434\u043E\u043C ${String(code)}: ${message}` };
  }
  const rows = body["data"];
  if (!Array.isArray(rows)) return { ok: false, error: "\u0412 \u043E\u0442\u0432\u0435\u0442\u0435 \u0431\u0438\u0440\u0436\u0438 \u043D\u0435\u0442 \u043C\u0430\u0441\u0441\u0438\u0432\u0430 data." };
  const byTime = /* @__PURE__ */ new Map();
  let dropped = 0;
  let duplicates = 0;
  for (const raw2 of rows) {
    if (!Array.isArray(raw2) || raw2.length < 9) {
      dropped += 1;
      continue;
    }
    const openTime = Number(raw2[0]);
    const open = finite(raw2[1]);
    const high = finite(raw2[2]);
    const low = finite(raw2[3]);
    const close = finite(raw2[4]);
    const confirm = String(raw2[8]);
    if (!Number.isInteger(openTime) || openTime <= 0 || open === null || high === null || low === null || close === null) {
      dropped += 1;
      continue;
    }
    if (confirm !== "1") {
      dropped += 1;
      continue;
    }
    const top = Math.max(open, close, high);
    const bottom = Math.min(open, close, low);
    if (high < bottom || low > top) {
      dropped += 1;
      continue;
    }
    if (byTime.has(openTime)) duplicates += 1;
    byTime.set(openTime, { openTime, open, high, low, close });
  }
  const bars = [];
  for (const bar of byTime.values()) bars.push(bar);
  bars.sort((a, b) => a.openTime - b.openTime);
  return { ok: true, bars, dropped, duplicates };
}
function toBars(times, closes, intervalMs) {
  const bars = [];
  const step = intervalMs > 0 ? intervalMs : 9e5;
  const timed = times !== null && times.length === closes.length;
  for (let i = 0; i < closes.length; i++) {
    const close = closes[i] ?? 0;
    const previous = i > 0 ? closes[i - 1] ?? close : close;
    bars.push(bodyBar(timed ? times[i] ?? i * step : i * step, previous, close));
  }
  return bars;
}
function historyUrl(venue, after) {
  const params = new URLSearchParams({
    instId: venue.instId,
    bar: `${venue.intervalMinutes}m`,
    limit: String(venue.pageLimit)
  });
  if (after !== null) params.set("after", String(after));
  return `${venue.historyUrl}?${params.toString()}`;
}

// src/model.ts
var VOL_WINDOW = 48;
var MIN_RETURNS = 200;
var TAIL_QUANTILE = 0.9;
var SPARK_POINTS = 96;
var SPARK_WIDTH = 300;
var SPARK_HEIGHT = 64;
var REGIME_LABELS = ["\u0421\u043F\u043E\u043A\u043E\u0439\u043D\u044B\u0439 \u0440\u044B\u043D\u043E\u043A", "\u0421\u0440\u0435\u0434\u043D\u044F\u044F \u0432\u043E\u043B\u0430\u0442\u0438\u043B\u044C\u043D\u043E\u0441\u0442\u044C", "\u0410\u043A\u0442\u0438\u0432\u043D\u044B\u0439 \u0440\u044B\u043D\u043E\u043A"];
function average(values) {
  let sum = 0;
  for (const value of values) sum += value;
  return values.length > 0 ? sum / values.length : Number.NaN;
}
function deviation(values) {
  if (values.length < 2) return Number.NaN;
  const mean = average(values);
  let sum = 0;
  for (const value of values) {
    const diff = value - mean;
    sum += diff * diff;
  }
  return Math.sqrt(sum / (values.length - 1));
}
function quantile(sorted, p) {
  if (sorted.length === 0) return Number.NaN;
  const position = (sorted.length - 1) * p;
  const low = Math.floor(position);
  const high = Math.min(sorted.length - 1, low + 1);
  const lowValue = sorted[low] ?? Number.NaN;
  const highValue = sorted[high] ?? lowValue;
  return lowValue + (highValue - lowValue) * (position - low);
}
function fitGpd(exceedances) {
  const n = exceedances.length;
  if (n < 40) return null;
  const sorted = exceedances.slice().sort((a, b) => a - b);
  let a0 = 0;
  for (const value of sorted) a0 += value;
  a0 /= n;
  let a1 = 0;
  for (let i = 0; i < n; i++) {
    a1 += (n - 1 - i) / (n - 1) * (sorted[i] ?? 0) / n;
  }
  if (!(a0 > 0) || !(a1 > 0)) return null;
  const w = a0 / a1;
  let xi = (w - 4) / (w - 2);
  if (!Number.isFinite(xi)) return null;
  xi = Math.min(Math.max(xi, -0.5), 0.95);
  const beta = a0 * (1 - xi);
  if (!Number.isFinite(beta) || beta <= 0) return null;
  return { xi, beta };
}
function empiricalSurvival(sorted, distance) {
  const n = sorted.length;
  if (n === 0) return Number.NaN;
  if (distance < (sorted[0] ?? 0)) return 1;
  if (distance >= (sorted[n - 1] ?? 0)) return 0;
  let low = 0;
  let high = n;
  while (low < high) {
    const mid = low + high >>> 1;
    if ((sorted[mid] ?? 0) <= distance) low = mid + 1;
    else high = mid;
  }
  return (n - low) / n;
}
function gpdSurvival(x, xi, beta) {
  if (x <= 0) return 1;
  if (Math.abs(xi) < 1e-9) return Math.exp(-x / beta);
  const base = 1 + xi * x / beta;
  if (base <= 1e-12) return 0;
  return Math.pow(base, -1 / xi);
}
function buildDirection(values) {
  const sorted = values.slice().sort((a, b) => a - b);
  const n = sorted.length;
  const threshold = quantile(sorted, TAIL_QUANTILE);
  const exceedances = [];
  for (const value of sorted) {
    if (value > threshold) exceedances.push(value - threshold);
  }
  const fit = fitGpd(exceedances);
  const fallbackBeta = exceedances.length > 0 ? average(exceedances) : 1;
  return {
    sampleSize: n,
    exceedances: exceedances.length,
    threshold,
    tailProbability: n > 0 ? exceedances.length / n : 0,
    xi: fit ? fit.xi : 0,
    beta: fit ? fit.beta : fallbackBeta,
    gpd: fit !== null,
    mean: average(sorted),
    sd: deviation(sorted),
    sorted
  };
}
function survival(fit, distance) {
  if (!Number.isFinite(distance)) return Number.NaN;
  if (distance < fit.threshold || !fit.gpd) return empiricalSurvival(fit.sorted, distance);
  return fit.tailProbability * gpdSurvival(distance - fit.threshold, fit.xi, fit.beta);
}
function normalCdf(z) {
  const sign = z < 0 ? -1 : 1;
  const x = Math.abs(z) / Math.SQRT2;
  const t = 1 / (1 + 0.3275911 * x);
  const poly = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
  return 0.5 * (1 + sign * (1 - poly * Math.exp(-x * x)));
}
function normalSurvival(fit, distance) {
  if (!Number.isFinite(distance) || !Number.isFinite(fit.sd) || fit.sd <= 0) return Number.NaN;
  return 1 - normalCdf((distance - fit.mean) / fit.sd);
}
function regimeLabel(index) {
  return REGIME_LABELS[index] ?? REGIME_LABELS[1] ?? "";
}
function sparkPaths(closes) {
  const slice = closes.slice(-SPARK_POINTS);
  if (slice.length < 2) return { line: "", area: "" };
  let min = Number.POSITIVE_INFINITY;
  let max = Number.NEGATIVE_INFINITY;
  for (const value of slice) {
    if (value < min) min = value;
    if (value > max) max = value;
  }
  const span = max - min || 1;
  const pad = 3;
  const stepX = (SPARK_WIDTH - 2 * pad) / (slice.length - 1);
  const points = slice.map((value, index) => {
    const x = pad + index * stepX;
    const y = SPARK_HEIGHT - pad - (value - min) / span * (SPARK_HEIGHT - 2 * pad);
    return `${x.toFixed(2)},${y.toFixed(2)}`;
  });
  const line = `M${points.join(" L")}`;
  const area = `${line} L${(SPARK_WIDTH - pad).toFixed(2)},${SPARK_HEIGHT} L${pad.toFixed(2)},${SPARK_HEIGHT} Z`;
  return { line, area };
}
function kurtosisOf(returns) {
  const n = returns.length;
  if (n < 4) return Number.NaN;
  const mean = average(returns);
  let second = 0;
  let fourth = 0;
  for (const value of returns) {
    const diff = value - mean;
    second += diff * diff;
    fourth += diff * diff * diff * diff;
  }
  const variance = second / n;
  if (variance <= 0) return Number.NaN;
  return fourth / n / (variance * variance);
}
function buildModel(dataset) {
  const closes = dataset.closes;
  const returns = [];
  for (let i = 1; i < closes.length; i++) {
    const before = closes[i - 1] ?? 0;
    const after = closes[i] ?? 0;
    if (before > 0 && after > 0) returns.push(Math.log(after / before));
  }
  if (returns.length < MIN_RETURNS) {
    throw new Error(`\u0420\u044F\u0434 \u043A\u043E\u0440\u043E\u0447\u0435 ${MIN_RETURNS} \u0434\u043E\u0445\u043E\u0434\u043D\u043E\u0441\u0442\u0435\u0439: \u043C\u043E\u0434\u0435\u043B\u044C \u043D\u0435 \u043F\u043E\u0441\u0442\u0440\u043E\u0438\u0442\u044C.`);
  }
  const vol = new Array(returns.length).fill(Number.NaN);
  for (let i = VOL_WINDOW; i < returns.length; i++) {
    vol[i] = deviation(returns.slice(i - VOL_WINDOW, i));
  }
  const validVol = vol.filter((value) => Number.isFinite(value)).sort((a, b) => a - b);
  const q1 = quantile(validVol, 1 / 3);
  const q2 = quantile(validVol, 2 / 3);
  const hasSplit = q1 < q2;
  const classify = (value) => !hasSplit ? 1 : value <= q1 ? 0 : value <= q2 ? 1 : 2;
  const regimes = [];
  for (let index = 0; index < 3; index++) {
    const sample = [];
    for (let i = VOL_WINDOW; i < returns.length; i++) {
      const value = vol[i];
      if (value !== void 0 && Number.isFinite(value) && classify(value) === index) {
        sample.push(returns[i] ?? 0);
      }
    }
    regimes.push({
      index,
      label: regimeLabel(index),
      bars: sample.length,
      up: buildDirection(sample),
      down: buildDirection(sample.map((value) => -value))
    });
  }
  let currentVol = Number.NaN;
  for (let i = returns.length - 1; i >= VOL_WINDOW; i--) {
    const value = vol[i];
    if (value !== void 0 && Number.isFinite(value)) {
      currentVol = value;
      break;
    }
  }
  const interval = dataset.intervalMinutes > 0 ? dataset.intervalMinutes : 15;
  const barsPerDay = Math.max(1, Math.round(24 * 60 / interval));
  const dayVol = currentVol * Math.sqrt(barsPerDay);
  const paths = sparkPaths(closes);
  let minPrice = Number.POSITIVE_INFINITY;
  let maxPrice = Number.NEGATIVE_INFINITY;
  for (const value of closes) {
    if (value < minPrice) minPrice = value;
    if (value > maxPrice) maxPrice = value;
  }
  let jumpiest = 0;
  for (const value of returns) {
    if (Math.abs(value) > Math.abs(jumpiest)) jumpiest = value;
  }
  return {
    bars: closes.length,
    returns: returns.length,
    intervalMinutes: interval,
    firstPrice: closes[0] ?? 0,
    lastPrice: closes[closes.length - 1] ?? 0,
    minPrice,
    maxPrice,
    dailyVol: Number.isFinite(dayVol) ? dayVol : Number.NaN,
    currentVol,
    currentRegime: Number.isFinite(currentVol) ? classify(currentVol) : 1,
    terciles: [q1, q2],
    regimes,
    sparkline: paths.line,
    sparkArea: paths.area,
    kurtosis: kurtosisOf(returns),
    jumpiest
  };
}
function clampProbability(value) {
  if (!Number.isFinite(value)) return 0.5;
  return Math.min(Math.max(value, 1e-6), 1 - 1e-6);
}
function probabilitiesFor(model, move) {
  const regime = model.regimes[model.currentRegime] ?? model.regimes[1];
  if (!regime) {
    return { up: 0.5, down: 0.5, normalUp: 0.5, regimeIndex: 1, regimeLabel: regimeLabel(1) };
  }
  const up = survival(regime.up, move);
  const down = survival(regime.down, -move);
  const total = up + down;
  const upShare = total > 0 ? up / total : 0.5;
  const pUp = clampProbability(upShare);
  return {
    up: pUp,
    down: 1 - pUp,
    normalUp: clampProbability(normalSurvival(regime.up, move)),
    regimeIndex: regime.index,
    regimeLabel: regime.label
  };
}

// src/storage.ts
import { DatabaseSync as DatabaseSync2 } from "node:sqlite";
var db = new DatabaseSync2(appDataPath("extreme-log.sqlite"));
db.exec(`
  CREATE TABLE IF NOT EXISTS entries (
    id INTEGER PRIMARY KEY,
    created_at TEXT NOT NULL,
    spot REAL NOT NULL,
    strike REAL NOT NULL,
    price_up REAL NOT NULL,
    cost_points REAL NOT NULL,
    stake REAL NOT NULL,
    side TEXT NOT NULL,
    model_probability REAL NOT NULL,
    edge REAL NOT NULL,
    expected_profit REAL NOT NULL,
    regime TEXT NOT NULL
  )
`);
function toEntry(row) {
  return {
    id: row.id,
    createdAt: row.created_at,
    spot: row.spot,
    strike: row.strike,
    priceUp: row.price_up,
    costPoints: row.cost_points,
    stake: row.stake,
    side: row.side,
    modelProbability: row.model_probability,
    edge: row.edge,
    expectedProfit: row.expected_profit,
    regime: row.regime
  };
}
function entries(limit = 50) {
  const rows = db.prepare(
    `SELECT id, created_at, spot, strike, price_up, cost_points, stake, side,
              model_probability, edge, expected_profit, regime
         FROM entries
        ORDER BY id DESC
        LIMIT ?`
  ).all(limit);
  return rows.map(toEntry);
}
function createEntry(input) {
  const createdAt = (/* @__PURE__ */ new Date()).toISOString();
  const result = db.prepare(
    `INSERT INTO entries
        (created_at, spot, strike, price_up, cost_points, stake, side,
         model_probability, edge, expected_profit, regime)
       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
  ).run(
    createdAt,
    input.spot,
    input.strike,
    input.priceUp,
    input.costPoints,
    input.stake,
    input.side,
    input.modelProbability,
    input.edge,
    input.expectedProfit,
    input.regime
  );
  return {
    id: Number(result.lastInsertRowid),
    createdAt,
    ...input
  };
}
function removeEntry(id) {
  const result = db.prepare("DELETE FROM entries WHERE id = ?").run(id);
  return Number(result.changes) > 0;
}
function entryStats() {
  const row = db.prepare(
    `SELECT COUNT(*) AS count,
              COALESCE(SUM(CASE WHEN edge > 0 THEN 1 ELSE 0 END), 0) AS positive,
              COALESCE(AVG(edge), 0) AS average_edge
         FROM entries`
  ).get();
  return { count: Number(row.count), positive: Number(row.positive), averageEdge: Number(row.average_edge) };
}
db.exec(`
  CREATE TABLE IF NOT EXISTS series (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    venue TEXT,
    label TEXT NOT NULL,
    symbol TEXT NOT NULL,
    interval_minutes INTEGER NOT NULL,
    first_at INTEGER,
    last_at INTEGER,
    gaps INTEGER NOT NULL,
    fetched_at TEXT NOT NULL,
    filename TEXT,
    bars TEXT NOT NULL
  )
`);
db.exec(`
  CREATE TABLE IF NOT EXISTS dataset (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    label TEXT NOT NULL,
    filename TEXT,
    uploaded_at TEXT NOT NULL,
    interval_minutes INTEGER NOT NULL,
    first_at INTEGER,
    last_at INTEGER,
    gaps INTEGER NOT NULL,
    closes TEXT NOT NULL
  )
`);
var migrated = false;
function ensureMigrated() {
  if (migrated) return;
  migrated = true;
  migrateLegacySeries();
}
function decodeBars(text) {
  const bars = [];
  for (const chunk of text.split(",")) {
    const parts = chunk.split(":");
    if (parts.length === 2) {
      const openTime2 = Number(parts[0]);
      const close2 = Number(parts[1]);
      if (!Number.isInteger(openTime2) || !Number.isFinite(close2) || close2 <= 0) return null;
      const previous = bars.length > 0 ? bars[bars.length - 1].close : close2;
      bars.push({
        openTime: openTime2,
        open: previous,
        high: Math.max(previous, close2),
        low: Math.min(previous, close2),
        close: close2
      });
      continue;
    }
    if (parts.length !== 5) return null;
    const openTime = Number(parts[0]);
    const open = Number(parts[1]);
    const high = Number(parts[2]);
    const low = Number(parts[3]);
    const close = Number(parts[4]);
    if (!Number.isInteger(openTime) || !Number.isFinite(open) || !Number.isFinite(high) || !Number.isFinite(low) || !Number.isFinite(close) || open <= 0 || high <= 0 || low <= 0 || close <= 0) {
      return null;
    }
    bars.push({ openTime, open, high, low, close });
  }
  bars.sort((a, b) => a.openTime - b.openTime);
  return bars;
}
function encodeBars(bars) {
  return bars.map(
    (bar) => `${bar.openTime}:${bar.open.toFixed(2)}:${bar.high.toFixed(2)}:${bar.low.toFixed(2)}:${bar.close.toFixed(2)}`
  ).join(",");
}
function loadSeries() {
  ensureMigrated();
  const row = db.prepare(
    `SELECT venue, label, symbol, interval_minutes, first_at, last_at, gaps, fetched_at, filename, bars
         FROM series WHERE id = 1`
  ).get();
  if (!row) return null;
  const bars = decodeBars(row.bars);
  if (!bars || bars.length === 0) return null;
  return {
    venue: row.venue,
    label: row.label,
    symbol: row.symbol,
    intervalMinutes: row.interval_minutes,
    firstAt: row.first_at,
    lastAt: row.last_at,
    gaps: row.gaps,
    fetchedAt: row.fetched_at,
    filename: row.filename,
    bars
  };
}
function saveSeries(series) {
  db.prepare(
    `INSERT INTO series (id, venue, label, symbol, interval_minutes, first_at, last_at, gaps, fetched_at, filename, bars)
     VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
     ON CONFLICT(id) DO UPDATE SET
       venue = excluded.venue,
       label = excluded.label,
       symbol = excluded.symbol,
       interval_minutes = excluded.interval_minutes,
       first_at = excluded.first_at,
       last_at = excluded.last_at,
       gaps = excluded.gaps,
       fetched_at = excluded.fetched_at,
       filename = excluded.filename,
       bars = excluded.bars`
  ).run(
    series.venue,
    series.label,
    series.symbol,
    series.intervalMinutes,
    series.firstAt,
    series.lastAt,
    series.gaps,
    series.fetchedAt,
    series.filename,
    encodeBars(series.bars)
  );
}
function clearSeries() {
  db.prepare("DELETE FROM series WHERE id = 1").run();
  db.prepare("DELETE FROM dataset WHERE id = 1").run();
}
function loadLegacyCloses() {
  const row = db.prepare(
    `SELECT label, filename, uploaded_at, interval_minutes, closes
         FROM dataset WHERE id = 1`
  ).get();
  if (!row) return null;
  const closes = [];
  for (const chunk of row.closes.split(",")) {
    const value = Number(chunk);
    if (!Number.isFinite(value) || value <= 0) return null;
    closes.push(value);
  }
  if (closes.length === 0) return null;
  return {
    label: row.label,
    filename: row.filename,
    uploadedAt: row.uploaded_at,
    intervalMinutes: row.interval_minutes,
    closes
  };
}
function migrateLegacySeries() {
  if (loadSeries()) return;
  const legacy = loadLegacyCloses();
  if (!legacy) return;
  const step = Math.max(1, legacy.intervalMinutes) * 6e4;
  saveSeries({
    venue: null,
    label: legacy.label,
    symbol: "BTCUSDT",
    intervalMinutes: legacy.intervalMinutes,
    firstAt: null,
    lastAt: null,
    gaps: 0,
    fetchedAt: legacy.uploadedAt,
    filename: legacy.filename,
    bars: legacy.closes.map((close, index) => {
      const previous = index > 0 ? legacy.closes[index - 1] ?? close : close;
      return {
        openTime: index * step,
        open: previous,
        high: Math.max(previous, close),
        low: Math.min(previous, close),
        close
      };
    })
  });
}

// src/data.ts
function builtinDataset() {
  return {
    kind: "builtin",
    label: BUILTIN.label,
    source: `${BUILTIN.source}, \u0441\u043D\u0438\u043C\u043E\u043A ${BUILTIN.fetchedAt}`,
    symbol: BUILTIN.symbol,
    intervalMinutes: BUILTIN.intervalMinutes,
    firstAt: BUILTIN.startAt,
    lastAt: BUILTIN.startAt + (BUILTIN.bars - 1) * BUILTIN.intervalMinutes * 6e4,
    closes: builtinCloses(),
    times: null,
    gaps: 0,
    filename: null,
    uploadedAt: null,
    venue: null
  };
}
function timesOf(dataset) {
  if (dataset.times) return dataset.times;
  if (dataset.firstAt === null) return null;
  const step = Math.max(1, dataset.intervalMinutes) * 6e4;
  const out = [];
  for (let index = 0; index < dataset.closes.length; index++) out.push(dataset.firstAt + index * step);
  return out;
}
function datasetHasTime(dataset) {
  return timesOf(dataset) !== null;
}
function barsOf(dataset) {
  return toBars(timesOf(dataset), dataset.closes, dataset.intervalMinutes * 6e4);
}
function candlesOf(dataset) {
  const step = Math.max(1, dataset.intervalMinutes) * 6e4;
  const source = dataset.candles;
  if (source && source.length === dataset.closes.length) {
    const out = [];
    for (let index = 0; index < source.length; index++) {
      const candle = source[index];
      if (!candle) continue;
      out.push({
        openTime: candle.openTime ?? index * step,
        open: candle.open,
        high: candle.high,
        low: candle.low,
        close: candle.close
      });
    }
    return out;
  }
  return syntheticCandles(dataset.closes, timesOf(dataset), dataset.intervalMinutes);
}
function fromStored(series) {
  const bars = series.bars;
  return {
    kind: series.venue === null ? "uploaded" : "venue",
    label: series.label,
    source: series.venue === "okx-spot" ? "OKX public REST /api/v5/market/history-candles" : series.venue === null ? `\u0417\u0430\u0433\u0440\u0443\u0436\u0435\u043D\u043D\u044B\u0439 \u0444\u0430\u0439\u043B \xAB${series.label}\xBB` : `\u0421\u043E\u0445\u0440\u0430\u043D\u0451\u043D\u043D\u044B\u0439 \u0440\u044F\u0434 ${series.venue}`,
    symbol: series.symbol,
    intervalMinutes: series.intervalMinutes,
    firstAt: series.firstAt,
    lastAt: series.lastAt,
    closes: bars.map((bar) => bar.close),
    times: series.firstAt === null ? null : bars.map((bar) => bar.openTime),
    gaps: series.gaps,
    filename: series.filename,
    uploadedAt: series.fetchedAt,
    venue: series.venue
  };
}
var cache = null;
var cacheKey2 = "";
function currentDataset() {
  const row = loadSeries();
  if (row) return fromStored(row);
  return builtinDataset();
}
function activeData() {
  const dataset = currentDataset();
  const key = `${dataset.kind}:${dataset.venue ?? "none"}:${dataset.uploadedAt ?? "builtin"}:${dataset.closes.length}:${dataset.lastAt ?? "no-time"}`;
  if (cache && cacheKey2 === key) return cache;
  const model = buildModel(dataset);
  cache = { dataset, model, builtAt: (/* @__PURE__ */ new Date()).toISOString() };
  cacheKey2 = key;
  return cache;
}
function invalidate() {
  cache = null;
  cacheKey2 = "";
}
function persist(dataset, fetchedAt) {
  const bars = barsOf(dataset);
  saveSeries({
    venue: dataset.venue,
    label: dataset.label,
    symbol: dataset.symbol,
    intervalMinutes: dataset.intervalMinutes,
    firstAt: dataset.firstAt,
    lastAt: dataset.lastAt,
    gaps: dataset.gaps,
    fetchedAt,
    filename: dataset.filename,
    bars: bars.map((bar) => ({
      openTime: bar.openTime,
      open: bar.open,
      high: bar.high,
      low: bar.low,
      close: bar.close
    }))
  });
}
function gapsOf(bars, intervalMs) {
  let gaps = 0;
  for (let i = 1; i < bars.length; i++) {
    const diff = (bars[i]?.openTime ?? 0) - (bars[i - 1]?.openTime ?? 0);
    if (Math.abs(diff - intervalMs) > intervalMs * 0.25) gaps += 1;
  }
  return gaps;
}
function compose2(base, input, sameVenue) {
  const incoming = input.bars.slice().sort((a, b) => a.openTime - b.openTime);
  const byTime = /* @__PURE__ */ new Map();
  if (sameVenue) for (const bar of base) byTime.set(bar.openTime, bar);
  for (const bar of incoming) byTime.set(bar.openTime, bar);
  const bars = [];
  for (const bar of byTime.values()) bars.push(bar);
  bars.sort((a, b) => a.openTime - b.openTime);
  return { bars, gaps: gapsOf(bars, input.intervalMinutes * 6e4) };
}
function applyBarsChecked(input) {
  if (input.bars.length === 0) return { ok: false, error: "\u0411\u0438\u0440\u0436\u0430 \u043D\u0435 \u0432\u0435\u0440\u043D\u0443\u043B\u0430 \u043D\u0438 \u043E\u0434\u043D\u043E\u0433\u043E \u0437\u0430\u043A\u0440\u044B\u0442\u043E\u0433\u043E \u0431\u0430\u0440\u0430." };
  const current = currentDataset();
  const sameVenue = current.venue === input.venue && current.kind !== "builtin";
  const { bars, gaps } = compose2(barsOf(current), input, sameVenue);
  if (bars.length < 1200) {
    return {
      ok: false,
      error: `\u041F\u043E\u0441\u043B\u0435 \u043E\u0431\u043D\u043E\u0432\u043B\u0435\u043D\u0438\u044F ${bars.length} \u0431\u0430\u0440\u043E\u0432 \u2014 \u043C\u0435\u043D\u044C\u0448\u0435 1200, \u043C\u043E\u0434\u0435\u043B\u044C \u043D\u0435 \u043F\u043E\u0441\u0442\u0440\u043E\u0438\u0442\u044C.`
    };
  }
  const first = bars[0];
  const last = bars[bars.length - 1];
  if (!first || !last) return { ok: false, error: "\u041F\u0443\u0441\u0442\u043E\u0439 \u0440\u044F\u0434 \u043F\u043E\u0441\u043B\u0435 \u043E\u0431\u043D\u043E\u0432\u043B\u0435\u043D\u0438\u044F." };
  const fetchedAt = (/* @__PURE__ */ new Date()).toISOString();
  const dataset = {
    kind: "venue",
    label: input.label,
    source: input.source,
    symbol: input.symbol,
    intervalMinutes: input.intervalMinutes,
    firstAt: first.openTime,
    lastAt: last.openTime,
    closes: bars.map((bar) => bar.close),
    times: bars.map((bar) => bar.openTime),
    gaps,
    filename: null,
    uploadedAt: fetchedAt,
    venue: input.venue
  };
  persist(dataset, fetchedAt);
  invalidate();
  return { ok: true, data: activeData() };
}
function uploadDataset(text, filename) {
  if (Buffer.byteLength(text, "utf8") > MAX_UPLOAD_BYTES) {
    return { ok: false, error: "\u0424\u0430\u0439\u043B \u0431\u043E\u043B\u044C\u0448\u0435 8 \u041C\u0411 \u2014 \u0441\u043E\u043A\u0440\u0430\u0442\u0438\u0442\u0435 \u0438\u0441\u0442\u043E\u0440\u0438\u044E." };
  }
  const parsed = parseDataset(text, filename, (/* @__PURE__ */ new Date()).toISOString());
  if (!parsed.ok) return { ok: false, error: parsed.error };
  let model;
  try {
    model = buildModel(parsed.dataset);
  } catch (error) {
    const message = error instanceof Error ? error.message : "\u0420\u044F\u0434 \u043D\u0435 \u043F\u043E\u0434\u043E\u0448\u0451\u043B \u0434\u043B\u044F \u043C\u043E\u0434\u0435\u043B\u0438.";
    return { ok: false, error: message };
  }
  persist(parsed.dataset, parsed.dataset.uploadedAt ?? (/* @__PURE__ */ new Date()).toISOString());
  invalidate();
  return { ok: true, data: activeData() };
}
function resetDataset() {
  clearSeries();
  invalidate();
  return activeData();
}
function datasetOhlc(dataset) {
  if (dataset.candles && dataset.candles.length > 0) return true;
  if (dataset.kind === "venue") return true;
  const bars = candlesOf(dataset);
  return bars.some(
    (bar) => bar.high > Math.max(bar.open, bar.close) || bar.low < Math.min(bar.open, bar.close)
  );
}

// src/sync.ts
function safeUrl(raw2) {
  try {
    const url = new URL(raw2);
    return `${url.origin}${url.pathname}${url.search}`;
  } catch {
    return raw2.replace(/\/\/[^@/]*@/, "//");
  }
}
var MAX_FETCH_BARS = 6e3;
var REQUEST_TIMEOUT_MS = 8e3;
var OPEN_PAGES = 2;
var BACKFILL_PAGES = 12;
function defaultFetch() {
  return async (url) => {
    const response = await fetch(url, {
      headers: { accept: "application/json" },
      signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS)
    });
    return {
      ok: response.ok,
      status: response.status,
      json: () => response.json()
    };
  };
}
function errorCodeOf(text) {
  return /\b(EAI_AGAIN|ENOTFOUND|EAI_FAIL|ECONNREFUSED|ECONNRESET|EHOSTUNREACH|ENETUNREACH|ETIMEDOUT|UND_ERR_CONNECT_TIMEOUT)\b/.exec(
    text
  )?.[1] ?? null;
}
function describeChain(error, depth = 0) {
  if (error === null || error === void 0 || depth > 4) return "";
  if (typeof error === "string") return error;
  if (error instanceof Error) {
    const cause = error.cause;
    const own = `${error.name}: ${error.message}`;
    const nested = cause === void 0 ? "" : describeChain(cause, depth + 1);
    return nested === "" ? own : `${own} ${nested}`;
  }
  if (typeof error === "object") {
    const record = error;
    const parts = [];
    if (typeof record.code === "string") parts.push(record.code);
    if (typeof record.message === "string") parts.push(record.message);
    if (record.cause !== void 0) parts.push(describeChain(record.cause, depth + 1));
    return parts.join(" ");
  }
  return String(error);
}
function explainNetworkError(error) {
  const text = describeChain(error);
  const code = errorCodeOf(text);
  if (/timeout|abort/i.test(text)) {
    return `\u0411\u0438\u0440\u0436\u0430 \u043D\u0435 \u043E\u0442\u0432\u0435\u0442\u0438\u043B\u0430 \u0437\u0430 ${REQUEST_TIMEOUT_MS / 1e3} \u0441\u0435\u043A\u0443\u043D\u0434${code ? ` (${code})` : ""}: \u043F\u0440\u043E\u0432\u0435\u0440\u044C\u0442\u0435 \u0441\u0435\u0442\u044C \u0438 \u043F\u0440\u043E\u043A\u0441\u0438.`;
  }
  if (/EAI_AGAIN|ENOTFOUND|EAI_FAIL/i.test(text)) {
    return `\u041D\u0435 \u0443\u0434\u0430\u043B\u043E\u0441\u044C \u0440\u0430\u0437\u0440\u0435\u0448\u0438\u0442\u044C \u0438\u043C\u044F \u0431\u0438\u0440\u0436\u0438 (${code ?? "DNS"}): \u043F\u0440\u043E\u0432\u0435\u0440\u044C\u0442\u0435 DNS \u0438 \u043F\u0440\u043E\u043A\u0441\u0438 \u043A\u043E\u043D\u0442\u0443\u0440\u0430.`;
  }
  if (/ECONNREFUSED|ECONNRESET|EHOSTUNREACH|ENETUNREACH|UND_ERR_CONNECT_TIMEOUT/i.test(text)) {
    return `\u0421\u043E\u0435\u0434\u0438\u043D\u0435\u043D\u0438\u0435 \u0441 \u0431\u0438\u0440\u0436\u0435\u0439 \u043D\u0435 \u0443\u0441\u0442\u0430\u043D\u043E\u0432\u043B\u0435\u043D\u043E (${code ?? "\u0441\u0435\u0442\u044C"}): \u043F\u0440\u043E\u043A\u0441\u0438 \u0438\u043B\u0438 \u043C\u0435\u0436\u0441\u0435\u0442\u0435\u0432\u043E\u0439 \u044D\u043A\u0440\u0430\u043D \u0437\u0430\u043A\u0440\u044B\u0432\u0430\u0435\u0442 \u0432\u044B\u0445\u043E\u0434.`;
  }
  if (/CERT|TLS|SSL|self.signed/i.test(text)) {
    return "\u041E\u0448\u0438\u0431\u043A\u0430 TLS \u043F\u0440\u0438 \u043F\u043E\u0434\u043A\u043B\u044E\u0447\u0435\u043D\u0438\u0438 \u043A \u0431\u0438\u0440\u0436\u0435: \u043F\u0440\u043E\u0432\u0435\u0440\u044C\u0442\u0435 \u0441\u0435\u0440\u0442\u0438\u0444\u0438\u043A\u0430\u0442 \u043F\u0440\u043E\u043A\u0441\u0438 \u043A\u043E\u043D\u0442\u0443\u0440\u0430.";
  }
  return code ? `\u0421\u0435\u0442\u044C \u043D\u0435\u0434\u043E\u0441\u0442\u0443\u043F\u043D\u0430 (${code}): \u043F\u0440\u043E\u0432\u0435\u0440\u044C\u0442\u0435 \u043F\u0440\u043E\u043A\u0441\u0438 \u0438 DNS \u043A\u043E\u043D\u0442\u0443\u0440\u0430.` : "\u0421\u0435\u0442\u044C \u043D\u0435\u0434\u043E\u0441\u0442\u0443\u043F\u043D\u0430: \u0431\u0438\u0440\u0436\u0430 \u043D\u0435 \u043E\u0442\u0432\u0435\u0442\u0438\u043B\u0430, \u043F\u043E\u0434\u0440\u043E\u0431\u043D\u043E\u0441\u0442\u0438 \u0432 \u0436\u0443\u0440\u043D\u0430\u043B\u0435 \u043A\u043E\u043D\u0442\u0435\u0439\u043D\u0435\u0440\u0430.";
}
async function readPage(venue, after, fetchImpl) {
  const url = safeUrl(historyUrl(venue, after));
  let response;
  try {
    response = await fetchImpl(historyUrl(venue, after));
  } catch (error) {
    return { ok: false, error: `${explainNetworkError(error)} \u0410\u0434\u0440\u0435\u0441: ${url}`, url };
  }
  if (!response.ok) {
    if (response.status === 429) {
      return { ok: false, error: `\u0411\u0438\u0440\u0436\u0430 \u043E\u0433\u0440\u0430\u043D\u0438\u0447\u0438\u043B\u0430 \u0447\u0430\u0441\u0442\u043E\u0442\u0443 \u0437\u0430\u043F\u0440\u043E\u0441\u043E\u0432 (429) \u043D\u0430 ${url}: \u043F\u043E\u0432\u0442\u043E\u0440\u0438\u0442\u0435 \u0447\u0435\u0440\u0435\u0437 \u043C\u0438\u043D\u0443\u0442\u0443.`, url };
    }
    return { ok: false, error: `\u0411\u0438\u0440\u0436\u0430 \u043E\u0442\u0432\u0435\u0442\u0438\u043B\u0430 HTTP ${response.status} \u043D\u0430 ${url}.`, url };
  }
  let payload;
  try {
    payload = await response.json();
  } catch {
    return { ok: false, error: `\u041E\u0442\u0432\u0435\u0442 ${url} \u043D\u0435 \u0440\u0430\u0437\u043E\u0431\u0440\u0430\u043B\u0441\u044F \u043A\u0430\u043A JSON.`, url };
  }
  const parsed = parseOkxCandles(payload);
  if (!parsed.ok) return { ok: false, error: `${parsed.error} (${url})`, url };
  return { ok: true, bars: parsed.bars, dropped: parsed.dropped, url };
}
async function fetchBars(venue, options = {}) {
  const fetchImpl = options.fetchImpl ?? defaultFetch();
  const limit = Math.max(1, Math.min(options.pages ?? options.maxPages ?? 1, 40));
  const byTime = /* @__PURE__ */ new Map();
  let pages = 0;
  let dropped = 0;
  let after = null;
  let lastUrl = "";
  while (pages < limit && byTime.size < MAX_FETCH_BARS) {
    const page = await readPage(venue, after, fetchImpl);
    lastUrl = page.url;
    if (!page.ok) return page;
    pages += 1;
    dropped += page.dropped;
    if (page.bars.length === 0) break;
    let oldest = null;
    for (const bar of page.bars) {
      byTime.set(bar.openTime, bar);
      if (oldest === null || bar.openTime < oldest) oldest = bar.openTime;
    }
    if (oldest === null) break;
    if (after !== null && oldest >= after) break;
    after = oldest;
  }
  const bars = [];
  for (const bar of byTime.values()) bars.push(bar);
  bars.sort((a, b) => a.openTime - b.openTime);
  return { ok: true, bars: bars.slice(-MAX_FETCH_BARS), pages, dropped, lastUrl };
}
async function fetchFresh(venue, saved, options = {}) {
  const maxPages = Math.max(1, Math.min(options.maxPages ?? options.pages ?? 3, 12));
  const fetchImpl = options.fetchImpl ?? defaultFetch();
  const byTime = /* @__PURE__ */ new Map();
  const known = /* @__PURE__ */ new Set();
  let tail = null;
  if (saved && saved.length > 0) {
    for (const bar of saved) known.add(bar.openTime);
    tail = saved[saved.length - 1]?.openTime ?? null;
  }
  let pages = 0;
  let dropped = 0;
  let after = null;
  let lastUrl = "";
  const limitPages = tail === null ? 1 : maxPages;
  while (pages < limitPages) {
    const page = await readPage(venue, after, fetchImpl);
    lastUrl = page.url;
    if (!page.ok) return page;
    pages += 1;
    dropped += page.dropped;
    if (page.bars.length === 0) break;
    let oldest = null;
    for (const bar of page.bars) {
      byTime.set(bar.openTime, bar);
      if (oldest === null || bar.openTime < oldest) oldest = bar.openTime;
    }
    if (oldest === null) break;
    if (tail !== null && oldest <= tail) break;
    if (after !== null && oldest >= after) break;
    after = oldest;
  }
  const bars = [];
  for (const bar of byTime.values()) bars.push(bar);
  bars.sort((a, b) => a.openTime - b.openTime);
  return { ok: true, bars: bars.slice(-MAX_FETCH_BARS), pages, dropped, lastUrl };
}
var MIN_REFRESH_INTERVAL_MS = 6e4;
function decideRefresh(input) {
  if (input.venueId !== OKX.id) {
    return {
      kind: "replace",
      pages: BACKFILL_PAGES,
      reason: "\u0421\u043E\u0445\u0440\u0430\u043D\u0451\u043D\u043D\u044B\u0439 \u0440\u044F\u0434 \u0441 \u0434\u0440\u0443\u0433\u043E\u0439 \u043F\u043B\u043E\u0449\u0430\u0434\u043A\u0438 \u2014 \u043D\u0443\u0436\u043D\u0430 \u0438\u0441\u0442\u043E\u0440\u0438\u044F OKX"
    };
  }
  if (input.lastAt === null || input.bars < input.minBars) {
    return { kind: "replace", pages: BACKFILL_PAGES, reason: "\u0420\u044F\u0434 \u043A\u043E\u0440\u043E\u0447\u0435 \u043C\u0438\u043D\u0438\u043C\u0443\u043C\u0430 \u0438\u043B\u0438 \u0431\u0435\u0437 \u0432\u0440\u0435\u043C\u0435\u043D\u0438" };
  }
  const barMs = Math.max(1, input.intervalMinutes) * 6e4;
  const age = Math.max(0, input.now - input.lastAt);
  if (age < barMs) return { kind: "skip", reason: "\u0420\u044F\u0434 \u0441\u0432\u0435\u0436\u0438\u0439: \u043D\u043E\u0432\u044B\u0439 \u0431\u0430\u0440 \u0435\u0449\u0451 \u043D\u0435 \u0437\u0430\u043A\u0440\u044B\u043B\u0441\u044F" };
  const missed = Math.ceil(age / barMs);
  return { kind: "incremental", pages: missed > OKX.pageLimit ? BACKFILL_PAGES : OPEN_PAGES };
}
function shouldAttempt(lastAttemptAt, now) {
  if (lastAttemptAt === null || !Number.isFinite(lastAttemptAt)) return true;
  return now - lastAttemptAt >= MIN_REFRESH_INTERVAL_MS;
}

// src/refresh.ts
var OPEN_BUDGET_MS = 1800;
var state = {
  lastAttemptAt: null,
  lastSuccessAt: null,
  lastError: null,
  venueId: OKX.id,
  pages: 0,
  lastUrl: null
};
function refreshState() {
  return { ...state };
}
function resetRefreshState() {
  state.lastAttemptAt = null;
  state.lastSuccessAt = null;
  state.lastError = null;
  state.venueId = OKX.id;
  state.pages = 0;
  state.lastUrl = null;
}
var inFlight = null;
function withBudget(work, budgetMs) {
  if (budgetMs <= 0) return Promise.resolve("pending");
  return new Promise((resolve2) => {
    const timer = setTimeout(() => resolve2("pending"), budgetMs);
    work.then(
      (value) => {
        clearTimeout(timer);
        resolve2(value);
      },
      () => {
        clearTimeout(timer);
        resolve2("pending");
      }
    );
  });
}
async function refreshOnOpen(options = {}) {
  if (inFlight) {
    return {
      outcome: "pending",
      attempted: true,
      added: 0,
      message: "\u041E\u0431\u043D\u043E\u0432\u043B\u0435\u043D\u0438\u0435 \u0443\u0436\u0435 \u0432\u044B\u043F\u043E\u043B\u043D\u044F\u0435\u0442\u0441\u044F",
      url: null,
      venueId: (options.venue ?? OKX).id
    };
  }
  const budget = options.budgetMs ?? OPEN_BUDGET_MS;
  const work = runRefresh(options);
  inFlight = work;
  try {
    const raced = await withBudget(work, budget);
    if (raced === "pending") {
      return {
        outcome: "pending",
        attempted: true,
        added: 0,
        message: "\u0411\u0438\u0440\u0436\u0430 \u043D\u0435 \u043E\u0442\u0432\u0435\u0442\u0438\u043B\u0430 \u0432\u043E\u0432\u0440\u0435\u043C\u044F \u2014 \u043E\u0431\u043D\u043E\u0432\u043B\u0435\u043D\u0438\u0435 \u043F\u0440\u043E\u0434\u043E\u043B\u0436\u0430\u0435\u0442\u0441\u044F \u0432 \u0444\u043E\u043D\u0435",
        url: null,
        venueId: (options.venue ?? OKX).id
      };
    }
    return raced;
  } finally {
    void work.finally(() => {
      if (inFlight === work) inFlight = null;
    });
  }
}
async function runRefresh(options) {
  const venue = options.venue ?? OKX;
  const now = options.now ?? Date.now();
  const active = activeData();
  const dataset = active.dataset;
  if (!shouldAttempt(state.lastAttemptAt, now)) {
    return {
      outcome: "throttled",
      attempted: false,
      added: 0,
      message: "\u0411\u0438\u0440\u0436\u0430 \u0437\u0430\u043F\u0440\u0430\u0448\u0438\u0432\u0430\u043B\u0430\u0441\u044C \u043C\u0435\u043D\u044C\u0448\u0435 \u043C\u0438\u043D\u0443\u0442\u044B \u043D\u0430\u0437\u0430\u0434",
      url: null,
      venueId: venue.id
    };
  }
  const decision = decideRefresh({
    venueId: dataset.venue,
    bars: active.model.bars,
    lastAt: dataset.lastAt,
    now,
    intervalMinutes: dataset.intervalMinutes,
    minBars: MIN_BARS
  });
  if (decision.kind === "skip") {
    return {
      outcome: "skipped",
      attempted: false,
      added: 0,
      message: decision.reason,
      url: null,
      venueId: venue.id
    };
  }
  state.lastAttemptAt = now;
  state.venueId = venue.id;
  const saved = dataset.lastAt === null ? null : candlesOf(dataset);
  const fetched = decision.kind === "replace" ? await fetchBars(venue, { fetchImpl: options.fetchImpl, pages: decision.pages }) : await fetchFresh(venue, saved, { fetchImpl: options.fetchImpl, maxPages: decision.pages });
  state.lastUrl = fetched.lastUrl;
  if (!fetched.ok) {
    state.lastError = fetched.error;
    return {
      outcome: "failed",
      attempted: true,
      added: 0,
      message: fetched.error,
      url: fetched.lastUrl,
      venueId: venue.id
    };
  }
  const applied = applyBarsChecked({
    venue: venue.id,
    label: venue.label,
    symbol: venue.symbol,
    intervalMinutes: venue.intervalMinutes,
    bars: fetched.bars,
    source: `${venue.label}: \u043F\u0443\u0431\u043B\u0438\u0447\u043D\u044B\u0435 \u0441\u0432\u0435\u0447\u0438 OKX`
  });
  if (!applied.ok) {
    state.lastError = applied.error;
    return {
      outcome: "failed",
      attempted: true,
      added: 0,
      message: applied.error,
      url: fetched.lastUrl,
      venueId: venue.id
    };
  }
  state.lastSuccessAt = now;
  state.lastError = null;
  state.pages = fetched.pages;
  invalidate();
  const added = Math.max(0, applied.data.model.bars - active.model.bars);
  const replaced = decision.kind === "replace";
  return {
    outcome: replaced ? "replaced" : "updated",
    attempted: true,
    added: replaced ? applied.data.model.bars : added,
    message: replaced ? `\u0417\u0430\u0433\u0440\u0443\u0436\u0435\u043D\u0430 \u0438\u0441\u0442\u043E\u0440\u0438\u044F OKX: ${applied.data.model.bars.toLocaleString("ru-RU")} \u0431\u0430\u0440\u043E\u0432` : `\u0414\u043E\u0431\u0430\u0432\u043B\u0435\u043D\u043E \u0431\u0430\u0440\u043E\u0432: ${added}`,
    url: fetched.lastUrl,
    venueId: venue.id
  };
}

// src/trade.ts
function toNumber2(value) {
  if (typeof value === "number") return value;
  if (typeof value !== "string") return Number.NaN;
  const normalized = value.trim().replace(/\s+/g, "").replace(/\u00a0/g, "").replace(",", ".");
  if (normalized === "") return Number.NaN;
  return Number(normalized);
}
function parseTrade(fields) {
  const spot = toNumber2(fields.spot);
  const strikeRaw = fields.strike;
  const strike = strikeRaw === void 0 || strikeRaw === null || String(strikeRaw).trim() === "" ? spot : toNumber2(strikeRaw);
  const priceUp = toNumber2(fields.price);
  const costPoints = fields.costs === void 0 || fields.costs === null || String(fields.costs).trim() === "" ? 0.5 : toNumber2(fields.costs);
  const stakeRaw = fields.stake;
  const stake = stakeRaw === void 0 || stakeRaw === null || String(stakeRaw).trim() === "" ? 1e3 : toNumber2(stakeRaw);
  if (!Number.isFinite(spot) || spot <= 0) return { ok: false, error: "\u0423\u043A\u0430\u0436\u0438\u0442\u0435 \u0446\u0435\u043D\u0443 BTC \u0431\u043E\u043B\u044C\u0448\u0435 \u043D\u0443\u043B\u044F." };
  if (!Number.isFinite(strike) || strike <= 0) return { ok: false, error: "\u0421\u0442\u0440\u0430\u0439\u043A \u0434\u043E\u043B\u0436\u0435\u043D \u0431\u044B\u0442\u044C \u0431\u043E\u043B\u044C\u0448\u0435 \u043D\u0443\u043B\u044F." };
  if (!Number.isFinite(priceUp) || priceUp <= 0 || priceUp >= 1) {
    return { ok: false, error: "\u0426\u0435\u043D\u0430 Up \u0437\u0430\u0434\u0430\u0451\u0442\u0441\u044F \u0434\u043E\u043B\u0435\u0439 \u043E\u0442 0 \u0434\u043E 1, \u043D\u0430\u043F\u0440\u0438\u043C\u0435\u0440 0,52." };
  }
  if (!Number.isFinite(costPoints) || costPoints < 0 || costPoints > 20) {
    return { ok: false, error: "\u0418\u0437\u0434\u0435\u0440\u0436\u043A\u0438 \u0437\u0430\u0434\u0430\u044E\u0442\u0441\u044F \u0432 \u043F\u0440\u043E\u0446\u0435\u043D\u0442\u043D\u044B\u0445 \u043F\u0443\u043D\u043A\u0442\u0430\u0445 \u043E\u0442 0 \u0434\u043E 20." };
  }
  if (!Number.isFinite(stake) || stake < 0) return { ok: false, error: "\u0421\u0442\u0430\u0432\u043A\u0430 \u043D\u0435 \u043C\u043E\u0436\u0435\u0442 \u0431\u044B\u0442\u044C \u043E\u0442\u0440\u0438\u0446\u0430\u0442\u0435\u043B\u044C\u043D\u043E\u0439." };
  if (Math.abs(Math.log(strike / spot)) > 1.5) {
    return { ok: false, error: "\u0421\u0442\u0440\u0430\u0439\u043A \u0441\u043B\u0438\u0448\u043A\u043E\u043C \u0434\u0430\u043B\u0435\u043A\u043E \u043E\u0442 \u0441\u043F\u043E\u0442\u0430: \u0440\u0430\u0441\u0447\u0451\u0442 \u043F\u043E\u0442\u0435\u0440\u044F\u043B \u0431\u044B \u0441\u043C\u044B\u0441\u043B." };
  }
  return {
    ok: true,
    input: {
      spot: Math.round(spot * 100) / 100,
      strike: Math.round(strike * 100) / 100,
      priceUp,
      costPoints,
      stake
    }
  };
}
function outlook(side, modelProbability, price2, costs) {
  const breakeven = price2 + costs;
  const edge = modelProbability - breakeven;
  const expectedReturn = price2 > 0 ? (modelProbability - price2 - costs) / price2 : 0;
  return {
    side,
    label: side === "up" ? "Up" : "Down",
    price: price2,
    breakeven,
    modelProbability,
    edge,
    payoutRatio: price2 > 0 ? (1 - price2) / price2 : 0,
    expectedReturn
  };
}
function evaluateTrade(model, input) {
  const move = Math.log(input.strike / input.spot);
  const probabilities = probabilitiesFor(model, move);
  const costs = input.costPoints / 100;
  const up = outlook("up", probabilities.up, input.priceUp, costs);
  const down = outlook("down", probabilities.down, 1 - input.priceUp, costs);
  const best = up.edge >= down.edge ? up : down;
  const kellyRaw = best.breakeven > 0 && best.breakeven < 1 ? best.modelProbability - (1 - best.modelProbability) * best.breakeven / (1 - best.breakeven) : 0;
  return {
    input,
    move,
    movePercent: (Math.exp(move) - 1) * 100,
    probabilities,
    up,
    down,
    best,
    hasEdge: best.edge > 0,
    expectedProfit: input.stake * best.expectedReturn,
    kellyShare: Math.min(Math.max(kellyRaw, 0), 1) / 4
  };
}
function ladder(model, spot, percents = [-2, -1, -0.5, -0.25, -0.1, 0, 0.1, 0.25, 0.5, 1, 2]) {
  return percents.map((percent) => {
    const strike = spot * (1 + percent / 100);
    const probabilities = probabilitiesFor(model, Math.log(strike / spot));
    return {
      percent,
      strike: Math.round(strike * 100) / 100,
      up: probabilities.up,
      down: probabilities.down,
      normalUp: probabilities.normalUp,
      tailGap: (probabilities.up - probabilities.normalUp) * 100
    };
  });
}

// src/advice.ts
var MIN_EDGE = 5e-3;
var MAX_STAKE_SHARE = 0.05;
var ru = (value, digits = 1) => value.toLocaleString("ru-RU", { minimumFractionDigits: digits, maximumFractionDigits: digits });
var STALE_BARS = 8;
var CONFIDENT_EXCEEDANCES = 150;
var USABLE_EXCEEDANCES = 60;
function freshness(lastAt, intervalMinutes, now) {
  const barMs = Math.max(1, intervalMinutes) * 6e4;
  if (lastAt === null || !Number.isFinite(lastAt)) {
    return { bars: null, stale: false, text: "\u0423 \u0440\u044F\u0434\u0430 \u043D\u0435\u0442 \u043A\u0430\u043B\u0435\u043D\u0434\u0430\u0440\u043D\u043E\u0433\u043E \u0432\u0440\u0435\u043C\u0435\u043D\u0438: \u0441\u0432\u0435\u0436\u0435\u0441\u0442\u044C \u043D\u0435 \u043F\u0440\u043E\u0432\u0435\u0440\u0438\u0442\u044C" };
  }
  const bars = Math.max(0, Math.round((now - lastAt) / barMs));
  if (bars <= 1) {
    return { bars, stale: false, text: "\u0420\u044F\u0434 \u0441\u0432\u0435\u0436\u0438\u0439: \u043F\u043E\u0441\u043B\u0435\u0434\u043D\u0438\u0439 \u0431\u0430\u0440 \u0442\u043E\u043B\u044C\u043A\u043E \u0447\u0442\u043E \u0437\u0430\u043A\u0440\u044B\u043B\u0441\u044F" };
  }
  if (bars <= STALE_BARS) {
    return { bars, stale: false, text: `\u0420\u044F\u0434 \u043E\u0442\u0441\u0442\u0430\u043B \u043D\u0430 ${bars} \u0448\u0430\u0433\u0430 \u2014 \u0435\u0449\u0451 \u0440\u0430\u0431\u043E\u0447\u0438\u0439, \u043D\u043E \u043F\u0440\u043E\u0432\u0435\u0440\u044C\u0442\u0435 \u043E\u0431\u043D\u043E\u0432\u043B\u0435\u043D\u0438\u0435` };
  }
  const hours = bars * intervalMinutes / 60;
  const span = hours >= 48 ? `${Math.round(hours / 24)} \u0434\u043D.` : `${Math.round(hours)} \u0447`;
  return {
    bars,
    stale: true,
    text: `\u0420\u044F\u0434 \u043E\u0442\u0441\u0442\u0430\u043B \u043D\u0430 ${span}: \u0440\u044B\u043D\u043E\u043A \u0443\u0436\u0435 \u0434\u0440\u0443\u0433\u043E\u0439, \u0432\u0435\u0440\u0434\u0438\u043A\u0442 \u043D\u0435 \u0432\u044B\u0434\u0430\u0451\u0442\u0441\u044F`
  };
}
function clampPrice(value) {
  return Math.min(Math.max(value, 0), 1);
}
function reachable(value) {
  if (!Number.isFinite(value)) return null;
  if (value <= 0 || value >= 1) return null;
  return value;
}
function confidenceOf(exceedances, gpd) {
  if (gpd && exceedances >= CONFIDENT_EXCEEDANCES) {
    return {
      level: "high",
      text: `\u0425\u0432\u043E\u0441\u0442 \u0440\u0435\u0436\u0438\u043C\u0430 \u043E\u043F\u0438\u0440\u0430\u0435\u0442\u0441\u044F \u043D\u0430 ${exceedances} \u043F\u0440\u0435\u0432\u044B\u0448\u0435\u043D\u0438\u0439 \u043F\u043E\u0440\u043E\u0433\u0430 \u2014 \u043E\u0446\u0435\u043D\u043A\u0430 \u0443\u0441\u0442\u043E\u0439\u0447\u0438\u0432\u0430`
    };
  }
  if (gpd && exceedances >= USABLE_EXCEEDANCES) {
    return {
      level: "medium",
      text: `\u0425\u0432\u043E\u0441\u0442 \u043E\u043F\u0438\u0440\u0430\u0435\u0442\u0441\u044F \u043D\u0430 ${exceedances} \u043F\u0440\u0435\u0432\u044B\u0448\u0435\u043D\u0438\u0439 \u2014 \u043E\u0446\u0435\u043D\u043A\u0430 \u0440\u0430\u0431\u043E\u0447\u0430\u044F, \u043D\u043E \u0447\u0443\u0432\u0441\u0442\u0432\u0438\u0442\u0435\u043B\u044C\u043D\u0430 \u043A \u0440\u0435\u0436\u0438\u043C\u0443`
    };
  }
  if (exceedances > 0) {
    return {
      level: "low",
      text: `\u0412\u0441\u0435\u0433\u043E ${exceedances} \u043F\u0440\u0435\u0432\u044B\u0448\u0435\u043D\u0438\u0439 \u043F\u043E\u0440\u043E\u0433\u0430: \u0445\u0432\u043E\u0441\u0442 \u0442\u043E\u043D\u043A\u0438\u0439, \u0432\u0435\u0440\u043E\u044F\u0442\u043D\u043E\u0441\u0442\u044C \u0433\u0440\u0443\u0431\u0430\u044F`
    };
  }
  return { level: "low", text: "\u041F\u0440\u0435\u0432\u044B\u0448\u0435\u043D\u0438\u0439 \u043F\u043E\u0440\u043E\u0433\u0430 \u043D\u0435\u0442: \u043C\u043E\u0434\u0435\u043B\u044C \u043E\u0442\u0432\u0435\u0447\u0430\u0435\u0442 \u043F\u043E \u0432\u0441\u0435\u0439 \u0432\u044B\u0431\u043E\u0440\u043A\u0435, \u0445\u0432\u043E\u0441\u0442 \u043D\u0435 \u043E\u0446\u0435\u043D\u0451\u043D" };
}
function universalExits(barMinutes) {
  const horizon = barMinutes >= 60 ? `${Math.round(barMinutes / 60)} \u0447` : `${barMinutes} \u043C\u0438\u043D`;
  return [
    {
      id: "flip",
      title: "\u0412\u044B\u0439\u0442\u0438 \u043D\u0430 \u0440\u0430\u0437\u0432\u043E\u0440\u043E\u0442\u0435 \u043F\u0435\u0440\u0435\u0432\u0435\u0441\u0430",
      detail: "\u041F\u043E\u0441\u043B\u0435 \u0437\u0430\u043A\u0440\u044B\u0442\u0438\u044F \u043D\u043E\u0432\u043E\u0433\u043E \u0431\u0430\u0440\u0430 \u043C\u043E\u0434\u0435\u043B\u044C \u043F\u0435\u0440\u0435\u0441\u0447\u0438\u0442\u044B\u0432\u0430\u0435\u0442\u0441\u044F. \u0415\u0441\u043B\u0438 \u043F\u0435\u0440\u0435\u0432\u0435\u0441 \u043D\u0430 \u0441\u0442\u043E\u0440\u043E\u043D\u0435 \u0432\u0430\u0448\u0435\u0439 \u043F\u043E\u0437\u0438\u0446\u0438\u0438 \u043F\u043E \u0446\u0435\u043D\u0435 \u0432\u0445\u043E\u0434\u0430 \u0441\u0442\u0430\u043B \u043D\u0443\u043B\u0435\u0432\u044B\u043C \u0438\u043B\u0438 \u043E\u0442\u0440\u0438\u0446\u0430\u0442\u0435\u043B\u044C\u043D\u044B\u043C, \u043F\u0440\u0435\u0438\u043C\u0443\u0449\u0435\u0441\u0442\u0432\u043E \u0438\u0441\u0447\u0435\u0437\u043B\u043E \u2014 \u0432\u044B\u0445\u043E\u0434\u0438\u0442\u044C, \u0434\u0430\u0436\u0435 \u0435\u0441\u043B\u0438 \u0446\u0435\u043B\u044C \u043D\u0435 \u0434\u043E\u0441\u0442\u0438\u0433\u043D\u0443\u0442\u0430."
    },
    {
      id: "time",
      title: "\u041D\u0435 \u0442\u044F\u043D\u0443\u0442\u044C \u0434\u043E \u043F\u043E\u0441\u043B\u0435\u0434\u043D\u0435\u0439 \u043C\u0438\u043D\u0443\u0442\u044B",
      detail: `\u041A\u043E\u043D\u0442\u0440\u0430\u043A\u0442 \u043D\u0430 ${horizon} \u0440\u0430\u0441\u0441\u0447\u0438\u0442\u044B\u0432\u0430\u0435\u0442\u0441\u044F \u043F\u043E \u0446\u0435\u043D\u0435 BTC \u043F\u0440\u043E\u0442\u0438\u0432 \u0441\u0442\u0440\u0430\u0439\u043A\u0430 \u0432 \u043C\u043E\u043C\u0435\u043D\u0442 \u044D\u043A\u0441\u043F\u0438\u0440\u0430\u0446\u0438\u0438, \u0438 \u0434\u0435\u0440\u0436\u0430\u0442\u044C \u0435\u0433\u043E \u0434\u043E \u043A\u043E\u043D\u0446\u0430 \u043D\u0435 \u0437\u0430\u043F\u0440\u0435\u0449\u0435\u043D\u043E. \u041D\u043E \u0437\u0430 \u043F\u0430\u0440\u0443 \u043C\u0438\u043D\u0443\u0442 \u0434\u043E \u0440\u0430\u0441\u0447\u0451\u0442\u0430 \u0446\u0435\u043D\u0430 \u043A\u043E\u043D\u0442\u0440\u0430\u043A\u0442\u0430 \u043F\u043E\u0447\u0442\u0438 \u043D\u0435 \u0434\u0432\u0438\u0433\u0430\u0435\u0442\u0441\u044F: \u0437\u0430\u043A\u0440\u044B\u0432\u0430\u0442\u044C, \u0435\u0441\u043B\u0438 \u0441\u043C\u044B\u0441\u043B\u0430 \u0434\u0435\u0440\u0436\u0430\u0442\u044C \u0431\u043E\u043B\u044C\u0448\u0435 \u043D\u0435\u0442, \u0438 \u0432\u0445\u043E\u0434\u0438\u0442\u044C \u0437\u0430\u043D\u043E\u0432\u043E \u0442\u043E\u043B\u044C\u043A\u043E \u043F\u043E \u0441\u0432\u0435\u0436\u0435\u043C\u0443 \u0441\u0438\u0433\u043D\u0430\u043B\u0443.`
    }
  ];
}
function exitRules(side, fairPrice, barMinutes, kellyShare) {
  const name = side === "up" ? "Up" : "Down";
  const horizon = barMinutes >= 60 ? `${Math.round(barMinutes / 60)} \u0447` : `${barMinutes} \u043C\u0438\u043D`;
  const target = side === "up" ? `\u0426\u0435\u043D\u0430 Up \u0434\u043E\u0439\u0434\u0451\u0442 \u0434\u043E ${ru(fairPrice, 3)}` : `\u0426\u0435\u043D\u0430 Down \u0434\u043E\u0439\u0434\u0451\u0442 \u0434\u043E ${ru(fairPrice, 3)}`;
  return [
    {
      id: "target",
      title: "\u0417\u0430\u0431\u0440\u0430\u0442\u044C \u043F\u0435\u0440\u0435\u0432\u0435\u0441 \u043D\u0430 \u0446\u0435\u043B\u0438",
      detail: `${target} \u2014 \u044D\u0442\u043E \u0441\u043F\u0440\u0430\u0432\u0435\u0434\u043B\u0438\u0432\u0430\u044F \u0446\u0435\u043D\u0430 \u043F\u043E \u043C\u043E\u0434\u0435\u043B\u0438. \u0414\u0430\u043B\u044C\u0448\u0435 \u0440\u044B\u043D\u043E\u043A \u043F\u043B\u0430\u0442\u0438\u0442 \u0431\u043E\u043B\u044C\u0448\u0435, \u0447\u0435\u043C \u043A\u043E\u043D\u0442\u0440\u0430\u043A\u0442 \u0441\u0442\u043E\u0438\u0442: \u043F\u0435\u0440\u0435\u0432\u0435\u0441 \u0432\u044B\u0431\u0440\u0430\u043D \u0434\u043E \u043A\u043E\u043D\u0446\u0430. \u0415\u0441\u043B\u0438 \u043F\u043B\u043E\u0449\u0430\u0434\u043A\u0430 \u0437\u0430\u043A\u0440\u044B\u0432\u0430\u0435\u0442 \u043F\u043E\u0437\u0438\u0446\u0438\u044E \u0434\u043E \u044D\u043A\u0441\u043F\u0438\u0440\u0430\u0446\u0438\u0438, \u044D\u0442\u043E \u043B\u0443\u0447\u0448\u0430\u044F \u0442\u043E\u0447\u043A\u0430 \u0432\u044B\u0445\u043E\u0434\u0430.`
    },
    {
      id: "flip",
      title: "\u0412\u044B\u0439\u0442\u0438 \u043D\u0430 \u0440\u0430\u0437\u0432\u043E\u0440\u043E\u0442\u0435",
      detail: `\u041F\u043E\u0441\u043B\u0435 \u0437\u0430\u043A\u0440\u044B\u0442\u0438\u044F \u043D\u043E\u0432\u043E\u0433\u043E \u0431\u0430\u0440\u0430 \u043C\u043E\u0434\u0435\u043B\u044C \u043F\u0435\u0440\u0435\u0441\u0447\u0438\u0442\u044B\u0432\u0430\u0435\u0442\u0441\u044F. \u0415\u0441\u043B\u0438 \u043F\u0435\u0440\u0435\u0432\u0435\u0441 \u043D\u0430 \u0441\u0442\u043E\u0440\u043E\u043D\u0435 ${name} \u043F\u043E \u0432\u0430\u0448\u0435\u0439 \u0446\u0435\u043D\u0435 \u0432\u0445\u043E\u0434\u0430 \u0441\u0442\u0430\u043B \u043D\u0443\u043B\u0435\u0432\u044B\u043C \u0438\u043B\u0438 \u043E\u0442\u0440\u0438\u0446\u0430\u0442\u0435\u043B\u044C\u043D\u044B\u043C, \u043F\u0440\u0435\u0438\u043C\u0443\u0449\u0435\u0441\u0442\u0432\u043E \u0438\u0441\u0447\u0435\u0437\u043B\u043E \u2014 \u0432\u044B\u0445\u043E\u0434\u0438\u0442\u044C, \u0434\u0430\u0436\u0435 \u0435\u0441\u043B\u0438 \u0446\u0435\u043B\u044C \u043D\u0435 \u0434\u043E\u0441\u0442\u0438\u0433\u043D\u0443\u0442\u0430.`
    },
    {
      id: "time",
      title: "\u041D\u0435 \u0442\u044F\u043D\u0443\u0442\u044C \u0434\u043E \u043F\u043E\u0441\u043B\u0435\u0434\u043D\u0435\u0439 \u043C\u0438\u043D\u0443\u0442\u044B",
      detail: `\u041A\u043E\u043D\u0442\u0440\u0430\u043A\u0442 \u043D\u0430 ${horizon} \u0440\u0430\u0441\u0441\u0447\u0438\u0442\u044B\u0432\u0430\u0435\u0442\u0441\u044F \u043F\u043E \u0446\u0435\u043D\u0435 BTC \u043F\u0440\u043E\u0442\u0438\u0432 \u0441\u0442\u0440\u0430\u0439\u043A\u0430 \u0432 \u043C\u043E\u043C\u0435\u043D\u0442 \u044D\u043A\u0441\u043F\u0438\u0440\u0430\u0446\u0438\u0438, \u0438 \u0434\u0435\u0440\u0436\u0430\u0442\u044C \u0435\u0433\u043E \u0434\u043E \u043A\u043E\u043D\u0446\u0430 \u043D\u0435 \u0437\u0430\u043F\u0440\u0435\u0449\u0435\u043D\u043E. \u041D\u043E \u0437\u0430 \u043F\u0430\u0440\u0443 \u043C\u0438\u043D\u0443\u0442 \u0434\u043E \u0440\u0430\u0441\u0447\u0451\u0442\u0430 \u0446\u0435\u043D\u0430 \u043A\u043E\u043D\u0442\u0440\u0430\u043A\u0442\u0430 \u043F\u043E\u0447\u0442\u0438 \u043D\u0435 \u0434\u0432\u0438\u0433\u0430\u0435\u0442\u0441\u044F: \u0437\u0430\u043A\u0440\u044B\u0432\u0430\u0442\u044C, \u0435\u0441\u043B\u0438 \u0441\u043C\u044B\u0441\u043B\u0430 \u0434\u0435\u0440\u0436\u0430\u0442\u044C \u0431\u043E\u043B\u044C\u0448\u0435 \u043D\u0435\u0442, \u0438 \u0432\u0445\u043E\u0434\u0438\u0442\u044C \u0437\u0430\u043D\u043E\u0432\u043E \u0442\u043E\u043B\u044C\u043A\u043E \u043F\u043E \u0441\u0432\u0435\u0436\u0435\u043C\u0443 \u0441\u0438\u0433\u043D\u0430\u043B\u0443.`
    },
    {
      id: "size",
      title: "\u041E\u0433\u0440\u0430\u043D\u0438\u0447\u0438\u0442\u044C \u0441\u0442\u0430\u0432\u043A\u0443",
      detail: kellyShare >= MAX_STAKE_SHARE ? `\u0421\u0442\u0430\u0432\u043A\u0430 \u043D\u0435 \u0431\u043E\u043B\u044C\u0448\u0435 ${ru(MAX_STAKE_SHARE * 100)}% \u043E\u0442 \u0431\u0430\u043D\u043A\u0430: \u044D\u0442\u043E \u043F\u043E\u0442\u043E\u043B\u043E\u043A \u043F\u0440\u0430\u0432\u0438\u043B\u0430, \u0430 \u0440\u0430\u0441\u0447\u0451\u0442 \u041A\u0435\u043B\u043B\u0438 \u0434\u0430\u043B \u0431\u044B \u0431\u043E\u043B\u044C\u0448\u0435 \u2014 \u0442\u0430\u043A\u043E\u0439 \u043F\u0435\u0440\u0435\u0432\u0435\u0441 \u0447\u0430\u0449\u0435 \u043E\u0437\u043D\u0430\u0447\u0430\u0435\u0442 \u043E\u0448\u0438\u0431\u043A\u0443 \u043E\u0446\u0435\u043D\u043A\u0438, \u0447\u0435\u043C \u043D\u0430\u0445\u043E\u0434\u043A\u0443. \u041F\u0440\u0438 \u043F\u0440\u043E\u0438\u0433\u0440\u044B\u0448\u0435 \u0442\u0435\u0440\u044F\u0435\u0442\u0441\u044F \u0432\u0441\u044F \u0441\u0442\u0430\u0432\u043A\u0430, \u0430 \u043D\u0435 \u0435\u0451 \u0447\u0430\u0441\u0442\u044C.` : `\u0421\u0442\u0430\u0432\u043A\u0430 \u043D\u0435 \u0431\u043E\u043B\u044C\u0448\u0435 ${ru(kellyShare * 100)}% \u043E\u0442 \u0431\u0430\u043D\u043A\u0430: \u0440\u0430\u0441\u0447\u0451\u0442 \u041A\u0435\u043B\u043B\u0438, \u0443\u043C\u0435\u043D\u044C\u0448\u0435\u043D\u043D\u044B\u0439 \u0432\u0447\u0435\u0442\u0432\u0435\u0440\u043E. \u041F\u0440\u0438 \u043F\u0440\u043E\u0438\u0433\u0440\u044B\u0448\u0435 \u0442\u0435\u0440\u044F\u0435\u0442\u0441\u044F \u0432\u0441\u044F \u0441\u0442\u0430\u0432\u043A\u0430, \u0430 \u043D\u0435 \u0435\u0451 \u0447\u0430\u0441\u0442\u044C: \u043F\u0440\u0438 \u0441\u0435\u0440\u0438\u0438 \u043D\u0435\u0443\u0434\u0430\u0447 \u0440\u0430\u0437\u043C\u0435\u0440 \u0440\u0430\u0441\u0442\u0451\u0442 \u0431\u044B\u0441\u0442\u0440\u0435\u0435, \u0447\u0435\u043C \u043A\u0430\u0436\u0435\u0442\u0441\u044F.`
    }
  ];
}
function advise(model, input, context) {
  const move = Math.log(input.strike / input.spot);
  const probabilities = probabilitiesFor(model, move);
  const costs = input.costPoints / 100;
  const barMinutes = context.intervalMinutes && context.intervalMinutes > 0 ? context.intervalMinutes : model.intervalMinutes > 0 ? model.intervalMinutes : 15;
  const regime = model.regimes[probabilities.regimeIndex] ?? model.regimes[1];
  const pUp = probabilities.up;
  const pDown = probabilities.down;
  const upEntryRaw = pUp - costs;
  const downEntryRaw = pUp + costs;
  const thresholds = {
    upEntry: reachable(upEntryRaw),
    downEntry: reachable(downEntryRaw),
    band: downEntryRaw - upEntryRaw
  };
  const upZone = upEntryRaw - MIN_EDGE;
  const downZone = downEntryRaw + MIN_EDGE;
  const inUpZone = input.priceUp <= upZone;
  const inDownZone = input.priceUp >= downZone;
  let distance = 0;
  let distanceTo = null;
  if (!inUpZone && !inDownZone) {
    const toUp = input.priceUp - upZone;
    const toDown = downZone - input.priceUp;
    if (toUp <= toDown) {
      distance = toUp;
      distanceTo = "up";
    } else {
      distance = toDown;
      distanceTo = "down";
    }
  }
  const edge = inUpZone ? pUp - (input.priceUp + costs) : inDownZone ? pDown - (1 - input.priceUp + costs) : Math.max(pUp - (input.priceUp + costs), pDown - (1 - input.priceUp + costs));
  const side = inUpZone ? "up" : inDownZone ? "down" : null;
  const fairPrice = side === "down" ? pDown : pUp;
  const marketPrice = side === "down" ? clampPrice(1 - input.priceUp) : input.priceUp;
  const exceedances = regime ? side === "down" ? regime.down.exceedances : regime.up.exceedances : 0;
  const gpd = regime ? side === "down" ? regime.down.gpd : regime.up.gpd : false;
  const confidence = confidenceOf(exceedances, gpd);
  const fresh = freshness(context.lastAt, barMinutes, context.now);
  const cautions = [];
  if (fresh.bars === null) {
    cautions.push("\u0423 \u0440\u044F\u0434\u0430 \u043D\u0435\u0442 \u043A\u0430\u043B\u0435\u043D\u0434\u0430\u0440\u043D\u043E\u0433\u043E \u0432\u0440\u0435\u043C\u0435\u043D\u0438: \u043F\u0440\u0438\u043B\u043E\u0436\u0435\u043D\u0438\u0435 \u043D\u0435 \u043C\u043E\u0436\u0435\u0442 \u043F\u043E\u0434\u0442\u0432\u0435\u0440\u0434\u0438\u0442\u044C, \u0447\u0442\u043E \u043C\u043E\u0434\u0435\u043B\u044C \u043F\u043E\u0441\u0442\u0440\u043E\u0435\u043D\u0430 \u043F\u043E \u0441\u0432\u0435\u0436\u0435\u043C\u0443 \u0440\u044B\u043D\u043A\u0443.");
  }
  if (confidence.level === "low") cautions.push(confidence.text);
  if (regime && regime.bars < 400) {
    cautions.push(`\u0412 \u0440\u0435\u0436\u0438\u043C\u0435 \xAB${regime.label}\xBB \u0432\u0441\u0435\u0433\u043E ${regime.bars} \u0431\u0430\u0440\u043E\u0432: \u0440\u0435\u0434\u043A\u0438\u0435 \u0434\u0432\u0438\u0436\u0435\u043D\u0438\u044F \u0442\u0430\u043C \u043F\u0440\u0435\u0434\u0441\u0442\u0430\u0432\u043B\u0435\u043D\u044B \u0441\u043B\u0430\u0431\u043E.`);
  }
  if (input.costPoints >= 3) {
    cautions.push(`\u0418\u0437\u0434\u0435\u0440\u0436\u043A\u0438 ${ru(input.costPoints)} \u043F.\u043F. \u2014 \u044D\u0442\u043E \u0448\u0438\u0440\u043E\u043A\u0430\u044F \u043F\u043E\u043B\u043E\u0441\u0430 \u043E\u0436\u0438\u0434\u0430\u043D\u0438\u044F: \u043A\u043E\u0440\u043E\u0442\u043A\u0438\u0435 \u0441\u0438\u0433\u043D\u0430\u043B\u044B \u043D\u0435 \u043E\u0442\u043E\u0431\u044C\u044E\u0442 \u0432\u0445\u043E\u0434.`);
  }
  const zoneText = thresholds.upEntry === null && thresholds.downEntry === null ? "\u0442\u043E\u0440\u0433\u043E\u0432\u044B\u0445 \u0437\u043E\u043D \u043D\u0430 \u044D\u0442\u043E\u0439 \u043E\u0441\u0438 \u043D\u0435\u0442" : `\u0440\u043E\u0441\u0442 \u0432\u044B\u0433\u043E\u0434\u0435\u043D \u043D\u0435 \u0434\u043E\u0440\u043E\u0436\u0435 ${thresholds.upEntry === null ? "\u2014" : ru(thresholds.upEntry, 3)}, \u043F\u0430\u0434\u0435\u043D\u0438\u0435 \u2014 \u043D\u0435 \u0434\u0435\u0448\u0435\u0432\u043B\u0435 ${thresholds.downEntry === null ? "\u2014" : ru(thresholds.downEntry, 3)}`;
  if (fresh.stale) {
    return {
      verdict: "wait",
      waitKind: "stale",
      side: null,
      headline: "\u0416\u0434\u0430\u0442\u044C",
      reason: `${fresh.text}. \u041C\u043E\u0434\u0435\u043B\u044C \u043F\u043E\u0441\u0442\u0440\u043E\u0435\u043D\u0430 \u043F\u043E \u043F\u0440\u043E\u0448\u043B\u043E\u043C\u0443 \u0440\u044B\u043D\u043A\u0443, \u0438 \u043B\u044E\u0431\u043E\u0439 \u0432\u0445\u043E\u0434 \u043F\u043E \u043D\u0435\u0439 \u0431\u044B\u043B \u0431\u044B \u0441\u0442\u0430\u0432\u043A\u043E\u0439 \u043D\u0430 \u0438\u0441\u0442\u043E\u0440\u0438\u044E, \u0430 \u043D\u0435 \u043D\u0430 \u0442\u0435\u043A\u0443\u0449\u0438\u0435 \u0446\u0435\u043D\u044B.`,
      trigger: "\u041E\u0431\u043D\u043E\u0432\u0438\u0442\u0435 \u0440\u044F\u0434 \u0441 \u0431\u0438\u0440\u0436\u0438 \u2014 \u0442\u043E\u0433\u0434\u0430 \u043F\u043E\u0440\u043E\u0433\u0438 \u043F\u0435\u0440\u0435\u0441\u0447\u0438\u0442\u0430\u044E\u0442\u0441\u044F \u043F\u043E \u0441\u0432\u0435\u0436\u0438\u043C \u0431\u0430\u0440\u0430\u043C.",
      modelProbability: pUp,
      marketPrice: input.priceUp,
      fairPrice: pUp,
      edge,
      thresholds,
      distance,
      distanceTo,
      confidence: confidence.level,
      confidenceText: confidence.text,
      regimeLabel: probabilities.regimeLabel,
      exits: universalExits(barMinutes),
      cautions,
      barMinutes
    };
  }
  if (side !== null) {
    const isUp = side === "up";
    const direction = isUp ? "\u0440\u043E\u0441\u0442" : "\u043F\u0430\u0434\u0435\u043D\u0438\u0435";
    const label = isUp ? "Up" : "Down";
    return {
      verdict: isUp ? "up" : "down",
      waitKind: null,
      side,
      headline: isUp ? "\u041F\u043E\u043A\u0443\u043F\u0430\u0442\u044C Up" : "\u041F\u043E\u043A\u0443\u043F\u0430\u0442\u044C Down",
      reason: `\u0426\u0435\u043D\u0430 ${label} ${ru(marketPrice, 3)} \u043F\u0440\u043E\u0442\u0438\u0432 \u0441\u043F\u0440\u0430\u0432\u0435\u0434\u043B\u0438\u0432\u043E\u0439 ${ru(fairPrice, 3)}: \u0440\u044B\u043D\u043E\u043A \u043E\u0446\u0435\u043D\u0438\u0432\u0430\u0435\u0442 ${direction} \u0434\u0435\u0448\u0435\u0432\u043B\u0435 \u043C\u043E\u0434\u0435\u043B\u0438 \u043D\u0430 ${ru(Math.abs(edge) * 100)} \u043F.\u043F. \u043F\u043E\u0441\u043B\u0435 \u0438\u0437\u0434\u0435\u0440\u0436\u0435\u043A.`,
      trigger: null,
      modelProbability: isUp ? pUp : pDown,
      marketPrice,
      fairPrice,
      edge,
      thresholds,
      distance: 0,
      distanceTo: null,
      confidence: confidence.level,
      confidenceText: confidence.text,
      regimeLabel: probabilities.regimeLabel,
      exits: exitRules(side, fairPrice, barMinutes, kellyFor(pUp, input.priceUp, costs, isUp)),
      cautions,
      barMinutes
    };
  }
  const inBand = input.priceUp > upEntryRaw && input.priceUp < downEntryRaw;
  const waitKind = inBand ? "band" : "thin";
  const reason = inBand ? `\u0426\u0435\u043D\u0430 Up ${ru(input.priceUp, 3)} \u043B\u0435\u0436\u0438\u0442 \u0432 \u043F\u043E\u043B\u043E\u0441\u0435 \u0438\u0437\u0434\u0435\u0440\u0436\u0435\u043A ${ru(upEntryRaw * 100)}\u2013${ru(downEntryRaw * 100)} \u043A\u043E\u043F\u0435\u0435\u043A \u043D\u0430 \u0434\u043E\u043B\u043B\u0430\u0440: \u043D\u0430 \u043E\u0431\u0435\u0438\u0445 \u0441\u0442\u043E\u0440\u043E\u043D\u0430\u0445 \u043A\u043E\u043C\u0438\u0441\u0441\u0438\u044F \u0438 \u0441\u043F\u0440\u0435\u0434 \u0441\u044A\u0435\u0434\u0430\u044E\u0442 \u043F\u0435\u0440\u0435\u0432\u0435\u0441 \u043C\u043E\u0434\u0435\u043B\u0438.` : `\u0424\u043E\u0440\u043C\u0430\u043B\u044C\u043D\u044B\u0439 \u043F\u0435\u0440\u0435\u0432\u0435\u0441 \u0435\u0441\u0442\u044C, \u043D\u043E \u043E\u043D \u043C\u0435\u043D\u044C\u0448\u0435 ${ru(MIN_EDGE * 100)} \u043F.\u043F. \u2014 \u044D\u0442\u043E \u0441\u043E\u043F\u043E\u0441\u0442\u0430\u0432\u0438\u043C\u043E \u0441 \u043F\u043E\u0433\u0440\u0435\u0448\u043D\u043E\u0441\u0442\u044C\u044E \u043E\u0446\u0435\u043D\u043A\u0438 \u0445\u0432\u043E\u0441\u0442\u0430, \u0430 \u043D\u0435 \u0441 \u043F\u0440\u0435\u0438\u043C\u0443\u0449\u0435\u0441\u0442\u0432\u043E\u043C.`;
  const trigger = distanceTo === "up" && thresholds.upEntry !== null ? `\u041F\u043E\u043A\u0443\u043F\u0430\u0442\u044C Up \u0441\u0442\u0430\u043D\u0435\u0442 \u043E\u0441\u043C\u044B\u0441\u043B\u0435\u043D\u043D\u043E, \u043A\u043E\u0433\u0434\u0430 \u0446\u0435\u043D\u0430 Up \u043E\u043F\u0443\u0441\u0442\u0438\u0442\u0441\u044F \u0434\u043E ${ru(upZone * 100)} \u043A\u043E\u043F\u0435\u0439\u043A\u0438 \u0438\u043B\u0438 \u043D\u0438\u0436\u0435 (\u0441\u0435\u0439\u0447\u0430\u0441 ${ru(input.priceUp * 100)}).` : distanceTo === "down" && thresholds.downEntry !== null ? `\u041F\u043E\u043A\u0443\u043F\u0430\u0442\u044C Down \u0441\u0442\u0430\u043D\u0435\u0442 \u043E\u0441\u043C\u044B\u0441\u043B\u0435\u043D\u043D\u043E, \u043A\u043E\u0433\u0434\u0430 \u0446\u0435\u043D\u0430 Up \u043F\u043E\u0434\u043D\u0438\u043C\u0435\u0442\u0441\u044F \u0434\u043E ${ru(downZone * 100)} \u043A\u043E\u043F\u0435\u0439\u043A\u0438 \u0438\u043B\u0438 \u0432\u044B\u0448\u0435 (\u0441\u0435\u0439\u0447\u0430\u0441 ${ru(input.priceUp * 100)}).` : `\u0422\u043E\u0440\u0433\u043E\u0432\u044B\u0445 \u0437\u043E\u043D \u043D\u0435\u0442: ${zoneText}.`;
  return {
    verdict: "wait",
    waitKind,
    side: null,
    headline: "\u0416\u0434\u0430\u0442\u044C",
    reason,
    trigger,
    modelProbability: pUp,
    marketPrice: input.priceUp,
    fairPrice: pUp,
    edge,
    thresholds,
    distance,
    distanceTo,
    confidence: confidence.level,
    confidenceText: confidence.text,
    regimeLabel: probabilities.regimeLabel,
    exits: universalExits(barMinutes),
    cautions,
    barMinutes
  };
}
function kellyFor(pWin, price2, costs, isUp) {
  const breakeven = isUp ? price2 + costs : 1 - price2 + costs;
  if (!(breakeven > 0 && breakeven < 1)) return 0;
  const raw2 = pWin - (1 - pWin) * breakeven / (1 - breakeven);
  return Math.min(Math.max(raw2, 0) / 4, MAX_STAKE_SHARE);
}

// src/diagnostics.ts
function baseSource() {
  const configured = process.env.APP_OKX_BASE?.trim();
  const fromEnv = Boolean(configured && /^https?:\/\//.test(configured));
  return { base: okxBase(), source: fromEnv ? "env" : "default" };
}
function proxyHost(raw2) {
  if (raw2 === void 0 || raw2.trim() === "") return null;
  try {
    const url = new URL(raw2.trim());
    return url.host || null;
  } catch {
    const text = raw2.trim();
    const at = text.lastIndexOf("@");
    return at === -1 ? text : text.slice(at + 1).trim();
  }
}
var OFF_VALUES = /* @__PURE__ */ new Set(["", "0", "false", "off", "no"]);
function networkEnvironment(env = process.env) {
  const flag = env.NODE_USE_ENV_PROXY?.trim();
  return {
    httpsProxy: proxyHost(env.HTTPS_PROXY ?? env.https_proxy),
    httpProxy: proxyHost(env.HTTP_PROXY ?? env.http_proxy),
    envProxyFlag: flag !== void 0 && !OFF_VALUES.has(flag.toLowerCase())
  };
}
function diagnoseSource(env = process.env) {
  const { base, source } = baseSource();
  const network = networkEnvironment(env);
  const warnings = [];
  const proxy = network.httpsProxy ?? network.httpProxy;
  if (proxy === null) {
    warnings.push(
      "\u0412 \u043E\u043A\u0440\u0443\u0436\u0435\u043D\u0438\u0438 \u043D\u0435 \u0437\u0430\u0434\u0430\u043D HTTPS_PROXY: \u0435\u0441\u043B\u0438 \u043A\u043E\u043D\u0442\u0443\u0440 \u0432\u044B\u043F\u0443\u0441\u043A\u0430\u0435\u0442 \u043D\u0430\u0440\u0443\u0436\u0443 \u0442\u043E\u043B\u044C\u043A\u043E \u0447\u0435\u0440\u0435\u0437 \u043F\u0440\u043E\u043A\u0441\u0438, \u043E\u0431\u043D\u043E\u0432\u043B\u0435\u043D\u0438\u0435 \u043D\u0435 \u043F\u0440\u043E\u0439\u0434\u0451\u0442."
    );
  } else if (!network.envProxyFlag) {
    warnings.push(
      `\u041F\u0440\u043E\u043A\u0441\u0438 ${proxy} \u0437\u0430\u0434\u0430\u043D, \u043D\u043E NODE_USE_ENV_PROXY \u043D\u0435 \u0432\u043A\u043B\u044E\u0447\u0451\u043D: \u0432\u0441\u0442\u0440\u043E\u0435\u043D\u043D\u044B\u0439 fetch \u0432 Node 24 \u0442\u0430\u043A\u043E\u0439 \u043F\u0440\u043E\u043A\u0441\u0438 \u0438\u0433\u043D\u043E\u0440\u0438\u0440\u0443\u0435\u0442.`
    );
  }
  if (source === "env") {
    warnings.push(`\u0410\u0434\u0440\u0435\u0441 OKX \u043F\u043E\u0434\u043C\u0435\u043D\u0451\u043D \u043F\u0435\u0440\u0435\u043C\u0435\u043D\u043D\u043E\u0439 APP_OKX_BASE \u043D\u0430 ${base}: \u043F\u0440\u043E\u0432\u0435\u0440\u044C\u0442\u0435, \u0447\u0442\u043E \u044D\u0442\u043E \u0442\u043E\u0442 \u0436\u0435 \u043A\u043E\u043D\u0442\u0443\u0440.`);
  }
  const proxyText = proxy === null ? "\u041F\u0440\u043E\u043A\u0441\u0438 \u043D\u0435 \u0437\u0430\u0434\u0430\u043D \u2014 \u0437\u0430\u043F\u0440\u043E\u0441 \u043F\u043E\u0439\u0434\u0451\u0442 \u043D\u0430\u043F\u0440\u044F\u043C\u0443\u044E" : network.envProxyFlag ? `\u041F\u0440\u043E\u043A\u0441\u0438 ${proxy}, \u0444\u043B\u0430\u0433 NODE_USE_ENV_PROXY \u0432\u043A\u043B\u044E\u0447\u0451\u043D` : `\u041F\u0440\u043E\u043A\u0441\u0438 ${proxy}, \u043D\u043E \u0444\u043B\u0430\u0433 NODE_USE_ENV_PROXY \u0432\u044B\u043A\u043B\u044E\u0447\u0435\u043D \u2014 fetch \u0435\u0433\u043E \u043D\u0435 \u0443\u0432\u0438\u0434\u0438\u0442`;
  return {
    base,
    baseSource: source,
    venueLabel: OKX.label,
    network,
    networkText: proxyText,
    warnings
  };
}

// src/config.ts
var APP_TITLE = "\u0410\u043D\u0430\u043B\u0438\u0437 \u044D\u043A\u0441\u0442\u0440\u0435\u043C\u0430\u043B\u044C\u043D\u044B\u0445 \u0434\u0432\u0438\u0436\u0435\u043D\u0438\u0439 BTC";
var APP_STYLE = "iskra";

// src/chart.ts
var CHART_WIDTH = 360;
var CHART_HEIGHT = 220;
var PAD_LEFT = 6;
var PAD_RIGHT = 42;
var PAD_TOP = 10;
var PAD_BOTTOM = 20;
var PLOT_HEIGHT = CHART_HEIGHT - PAD_TOP - PAD_BOTTOM;
var PLOT_RIGHT = CHART_WIDTH - PAD_RIGHT;
function niceStep(rawStep) {
  const exponent = Math.floor(Math.log10(rawStep));
  const base = Math.pow(10, exponent);
  const fraction = rawStep / base;
  const step = fraction <= 1 ? 1 : fraction <= 2 ? 2 : fraction <= 2.5 ? 2.5 : fraction <= 5 ? 5 : 10;
  return step * base;
}
function priceTicks(low, high, count = 5) {
  const span = high - low;
  if (!(span > 0)) return [low];
  const step = niceStep(span / count);
  const start = Math.ceil(low / step) * step;
  const ticks = [];
  for (let value = start; value <= high + step * 1e-3 && ticks.length <= 10; value += step) {
    ticks.push(Math.round(value * 100) / 100);
  }
  return ticks.length > 0 ? ticks : [low, high];
}
function geometry(input) {
  const candles = input.candles;
  let low = Number.POSITIVE_INFINITY;
  let high = Number.NEGATIVE_INFINITY;
  for (const candle of candles) {
    if (candle.low < low) low = candle.low;
    if (candle.high > high) high = candle.high;
  }
  for (const level of [input.spot, input.strike]) {
    if (level !== null && Number.isFinite(level)) {
      if (level < low) low = level;
      if (level > high) high = level;
    }
  }
  if (!Number.isFinite(low) || !Number.isFinite(high)) {
    low = 0;
    high = 1;
  }
  if (!(high > low)) {
    const pad2 = Math.max(Math.abs(high) * 1e-3, 1);
    low -= pad2;
    high += pad2;
  }
  const pad = (high - low) * 0.04;
  const min = low - pad;
  const max = high + pad;
  const count = Math.max(1, candles.length);
  const slot = (PLOT_RIGHT - PAD_LEFT) / count;
  return {
    low: min,
    high: max,
    slot,
    bodyWidth: Math.max(0.8, Math.min(6, slot * 0.62)),
    left: PAD_LEFT,
    priceToY: (price2) => PAD_TOP + (max - price2) / (max - min) * PLOT_HEIGHT
  };
}
var timeFormat = new Intl.DateTimeFormat("ru-RU", {
  hour: "2-digit",
  minute: "2-digit",
  timeZone: "Europe/Moscow"
});
var dayFormat = new Intl.DateTimeFormat("ru-RU", {
  day: "2-digit",
  month: "2-digit",
  timeZone: "Europe/Moscow"
});
var fullFormat = new Intl.DateTimeFormat("ru-RU", {
  day: "2-digit",
  month: "2-digit",
  hour: "2-digit",
  minute: "2-digit",
  timeZone: "Europe/Moscow"
});
function tickLabel(at, intervalMinutes) {
  if (intervalMinutes >= 1440) return dayFormat.format(new Date(at));
  return timeFormat.format(new Date(at));
}
function fullLabel(at) {
  return `${fullFormat.format(new Date(at))} \u041C\u0421\u041A`;
}
function fmt(value, digits = 2) {
  return value.toLocaleString("ru-RU", { minimumFractionDigits: digits, maximumFractionDigits: digits });
}
function short(value) {
  return value.toLocaleString("ru-RU", {
    minimumFractionDigits: 0,
    maximumFractionDigits: value >= 1e3 ? 0 : 2
  });
}
function barLabel(index) {
  return `\u0431\u0430\u0440 ${index + 1}`;
}
function buildChart(input) {
  const candles = input.candles;
  const timeKnown = input.timeKnown !== false;
  const geo = geometry(input);
  const ticks = priceTicks(geo.low, geo.high);
  const gridParts = [];
  for (const tick of ticks) {
    const y = geo.priceToY(tick);
    gridParts.push(
      `<line x1="${PAD_LEFT}" y1="${y.toFixed(2)}" x2="${PLOT_RIGHT.toFixed(2)}" y2="${y.toFixed(2)}" class="chart__grid" />`,
      `<text x="${(PLOT_RIGHT + 4).toFixed(2)}" y="${(y + 3).toFixed(2)}" class="chart__axis">${short(tick)}</text>`
    );
  }
  const bodies = [];
  const hits = [];
  for (let index = 0; index < candles.length; index++) {
    const candle = candles[index];
    if (!candle) continue;
    const center = geo.left + geo.slot * (index + 0.5);
    const up = candle.close >= candle.open;
    const bodyTop = geo.priceToY(Math.max(candle.open, candle.close));
    const bodyBottom = geo.priceToY(Math.min(candle.open, candle.close));
    const bodyHeight = Math.max(0.8, bodyBottom - bodyTop);
    const wickTop = geo.priceToY(candle.high);
    const wickBottom = geo.priceToY(candle.low);
    const tone = up ? "chart__candle--up" : "chart__candle--down";
    const when = timeKnown ? fullLabel(candle.openTime) : barLabel(index);
    const tip = `${when} \xB7 O ${fmt(candle.open)} \xB7 H ${fmt(candle.high)} \xB7 L ${fmt(candle.low)} \xB7 C ${fmt(candle.close)}`;
    bodies.push(
      `<g class="chart__candle ${tone}" data-i="${index}"><line x1="${center.toFixed(2)}" y1="${wickTop.toFixed(2)}" x2="${center.toFixed(2)}" y2="${wickBottom.toFixed(2)}" class="chart__wick" /><rect x="${(center - geo.bodyWidth / 2).toFixed(2)}" y="${bodyTop.toFixed(2)}" width="${geo.bodyWidth.toFixed(2)}" height="${bodyHeight.toFixed(2)}" class="chart__body" /></g>`
    );
    hits.push(
      `<rect x="${(geo.left + geo.slot * index).toFixed(2)}" y="${PAD_TOP}" width="${geo.slot.toFixed(2)}" height="${PLOT_HEIGHT}" class="chart__hit" data-i="${index}" data-tip="${tip}" />`
    );
  }
  const levelLines = [];
  const levelLabels = [];
  const spotY = input.spot !== null && Number.isFinite(input.spot) ? geo.priceToY(input.spot) : null;
  const strikeY = input.strike !== null && Number.isFinite(input.strike) ? geo.priceToY(input.strike) : null;
  const crowded = spotY !== null && strikeY !== null && Math.abs(spotY - strikeY) < 13;
  const levelLabel = (y, text, tone, side) => {
    const width = Math.round(text.length * 6.4 + 9);
    const top = y - 13;
    const anchor = side === "left" ? "start" : "end";
    const textX = side === "left" ? PAD_LEFT + 4 : PLOT_RIGHT - 4;
    const x = side === "left" ? PAD_LEFT + 1 : PLOT_RIGHT - 3 - width;
    return `<g class="chart__level-chip"><rect x="${x.toFixed(2)}" y="${top.toFixed(2)}" width="${width}" height="12" rx="3" class="chart__level-chip-bg" /><text x="${textX.toFixed(2)}" y="${(y - 4.5).toFixed(2)}" text-anchor="${anchor}" class="chart__level-label ${tone}">${text}</text></g>`;
  };
  if (spotY !== null && input.spot !== null) {
    levelLines.push(
      `<line x1="${PAD_LEFT}" y1="${spotY.toFixed(2)}" x2="${PLOT_RIGHT.toFixed(2)}" y2="${spotY.toFixed(2)}" class="chart__level chart__level--spot" />`
    );
    levelLabels.push(levelLabel(spotY, `\u0441\u043F\u043E\u0442 ${short(input.spot)}`, "chart__level-label--spot", "left"));
  }
  if (strikeY !== null && input.strike !== null) {
    levelLines.push(
      `<line x1="${PAD_LEFT}" y1="${strikeY.toFixed(2)}" x2="${PLOT_RIGHT.toFixed(2)}" y2="${strikeY.toFixed(2)}" class="chart__level chart__level--strike" />`
    );
    levelLabels.push(
      levelLabel(strikeY, `\u0441\u0442\u0440\u0430\u0439\u043A ${short(input.strike)}`, "chart__level-label--strike", crowded ? "right" : "left")
    );
  }
  const timeParts = [];
  if (candles.length > 0) {
    const positions = candles.length === 1 ? [0] : [0, Math.floor(candles.length / 3), Math.floor(2 * candles.length / 3), candles.length - 1];
    for (const position of positions) {
      const candle = candles[position];
      if (!candle) continue;
      const center = geo.left + geo.slot * (position + 0.5);
      const anchor = position === 0 ? "start" : position === candles.length - 1 ? "end" : "middle";
      const caption = timeKnown ? tickLabel(candle.openTime, input.intervalMinutes) : barLabel(position);
      timeParts.push(
        `<text x="${center.toFixed(2)}" y="${CHART_HEIGHT - 6}" class="chart__axis chart__axis--x" text-anchor="${anchor}">${caption}</text>`
      );
    }
  }
  const svg = `<svg class="chart__svg" viewBox="0 0 ${CHART_WIDTH} ${CHART_HEIGHT}" preserveAspectRatio="xMidYMid meet" role="img" aria-label="\u0421\u0432\u0435\u0447\u043D\u043E\u0439 \u0433\u0440\u0430\u0444\u0438\u043A BTC \u0437\u0430 ${candles.length} \u0438\u043D\u0442\u0435\u0440\u0432\u0430\u043B\u043E\u0432"><g class="chart__grid-layer">${gridParts.join("")}</g><g class="chart__series">${bodies.join("")}</g><g class="chart__levels">${levelLines.join("")}</g><g class="chart__level-labels">${levelLabels.join("")}</g><g class="chart__x-axis">${timeParts.join("")}</g><g class="chart__hits">${hits.join("")}</g></svg>`;
  let dataLow = Number.POSITIVE_INFINITY;
  let dataHigh = Number.NEGATIVE_INFINITY;
  for (const candle of candles) {
    if (candle.low < dataLow) dataLow = candle.low;
    if (candle.high > dataHigh) dataHigh = candle.high;
  }
  return {
    svg,
    candles: candles.map((candle, index) => ({ ...candle, index })),
    low: Number.isFinite(dataLow) ? dataLow : geo.low,
    high: Number.isFinite(dataHigh) ? dataHigh : geo.high,
    ticks
  };
}

// src/views.ts
var pct = (value, digits = 1) => `${(value * 100).toLocaleString("ru-RU", {
  minimumFractionDigits: digits,
  maximumFractionDigits: digits
})}%`;
var signedPct = (value, digits = 1) => {
  const sign = value > 0 ? "+" : value < 0 ? "\u2212" : "";
  return `${sign}${Math.abs(value * 100).toLocaleString("ru-RU", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits
  })} \u043F.\u043F.`;
};
var signedPoints = (value, digits = 2) => {
  const sign = value > 0 ? "+" : value < 0 ? "\u2212" : "";
  return `${sign}${Math.abs(value).toLocaleString("ru-RU", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits
  })} \u043F.\u043F.`;
};
var signedPercent = (value, digits = 3) => {
  const sign = value > 0 ? "+" : value < 0 ? "\u2212" : "";
  return `${sign}${Math.abs(value).toLocaleString("ru-RU", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits
  })}%`;
};
var money = (value, digits = 2) => value.toLocaleString("ru-RU", { minimumFractionDigits: digits, maximumFractionDigits: digits });
var price = (value, digits = 2) => value.toLocaleString("ru-RU", { minimumFractionDigits: digits, maximumFractionDigits: digits });
var REGIME_LABELS2 = ["\u0421\u043F\u043E\u043A\u043E\u0439\u043D\u044B\u0439 \u0440\u044B\u043D\u043E\u043A", "\u0421\u0440\u0435\u0434\u043D\u044F\u044F \u0432\u043E\u043B\u0430\u0442\u0438\u043B\u044C\u043D\u043E\u0441\u0442\u044C", "\u0410\u043A\u0442\u0438\u0432\u043D\u044B\u0439 \u0440\u044B\u043D\u043E\u043A"];
var REGIME_TONES = ["badge--success", "badge--accent", "badge--danger"];
function regimeBadge(index) {
  return `<span class="badge ${REGIME_TONES[index] ?? "badge--accent"}">${escapeHTML(
    REGIME_LABELS2[index] ?? ""
  )}</span>`;
}
function navigation() {
  return [
    { href: "#advice", label: "\u0420\u0435\u043A\u043E\u043C\u0435\u043D\u0434\u0430\u0446\u0438\u044F" },
    { href: "#calc", label: "\u041A\u0430\u043B\u044C\u043A\u0443\u043B\u044F\u0442\u043E\u0440" },
    { href: "#scan", label: "\u0421\u043A\u0430\u043D\u0435\u0440" },
    { href: "#log", label: "\u0416\u0443\u0440\u043D\u0430\u043B" },
    { href: "#data", label: "\u0414\u0430\u043D\u043D\u044B\u0435" }
  ];
}
var dateTimeFormat = new Intl.DateTimeFormat("ru-RU", {
  day: "numeric",
  month: "short",
  year: "numeric",
  hour: "2-digit",
  minute: "2-digit",
  timeZone: "Europe/Moscow"
});
function moment(at) {
  if (at === null || !Number.isFinite(at)) return "\u043D\u0435\u0442 \u0432 \u0444\u0430\u0439\u043B\u0435";
  return dateTimeFormat.format(new Date(at));
}
function sourceAge(lastAt, intervalMinutes) {
  if (lastAt === null) {
    return { text: "\u0412 \u0444\u0430\u0439\u043B\u0435 \u043D\u0435\u0442 \u043A\u0430\u043B\u0435\u043D\u0434\u0430\u0440\u043D\u043E\u0433\u043E \u0432\u0440\u0435\u043C\u0435\u043D\u0438 \u2014 \u0441\u0432\u0435\u0436\u0435\u0441\u0442\u044C \u043D\u0435 \u043E\u043F\u0440\u0435\u0434\u0435\u043B\u0438\u0442\u044C", tone: "status--warn" };
  }
  const barMs = Math.max(1, intervalMinutes) * 6e4;
  const bars = Math.max(0, Math.round((Date.now() - lastAt) / barMs));
  if (bars <= 1) {
    return { text: "\u0420\u044F\u0434 \u0441\u0432\u0435\u0436\u0438\u0439: \u043F\u043E\u0441\u043B\u0435\u0434\u043D\u0438\u0439 \u0431\u0430\u0440 \u0442\u043E\u043B\u044C\u043A\u043E \u0447\u0442\u043E \u0437\u0430\u043A\u0440\u044B\u043B\u0441\u044F", tone: "status--ok" };
  }
  if (bars <= 4) {
    return { text: `\u041F\u043E\u0441\u043B\u0435\u0434\u043D\u0438\u0439 \u0431\u0430\u0440 ${bars} \u0448\u0430\u0433\u0430 \u043D\u0430\u0437\u0430\u0434 \u2014 \u0434\u0430\u043D\u043D\u044B\u0445 \u0434\u043E\u0441\u0442\u0430\u0442\u043E\u0447\u043D\u043E \u0434\u043B\u044F \u0440\u0430\u0441\u0447\u0451\u0442\u0430`, tone: "status--ok" };
  }
  if (bars <= 96) {
    return {
      text: `\u041F\u043E\u0441\u043B\u0435\u0434\u043D\u0438\u0439 \u0431\u0430\u0440 ${bars} \u0448\u0430\u0433\u043E\u0432 \u043D\u0430\u0437\u0430\u0434 (\u043E\u043A\u043E\u043B\u043E ${Math.round(bars / 4)} \u0447) \u2014 \u0440\u044F\u0434 \u0440\u0430\u0431\u043E\u0447\u0438\u0439, \u043D\u043E \u043D\u0435 \u0436\u0438\u0432\u043E\u0439`,
      tone: "status--warn"
    };
  }
  const days = Math.round(bars / 96);
  return { text: `\u041F\u043E\u0441\u043B\u0435\u0434\u043D\u0438\u0439 \u0431\u0430\u0440 ${days} \u0434\u043D. \u043D\u0430\u0437\u0430\u0434 \u2014 \u0440\u044B\u043D\u043E\u043A \u0443\u0436\u0435 \u0434\u0440\u0443\u0433\u043E\u0439, \u0440\u044F\u0434 \u0443\u0441\u0442\u0430\u0440\u0435\u043B`, tone: "status--error" };
}
function changePercent(model) {
  if (model.firstPrice <= 0) return 0;
  return (model.lastPrice / model.firstPrice - 1) * 100;
}
function venueName(venue) {
  if (venue === "okx-spot") return "OKX";
  if (venue === "bybit-spot") return "Bybit";
  if (venue === "binance-spot") return "Binance";
  return venue === null ? "\u0444\u0430\u0439\u043B" : venue;
}
function dataCard(data, refresh) {
  const { dataset, model, builtAt } = data;
  const age = sourceAge(dataset.lastAt, dataset.intervalMinutes);
  const change = changePercent(model);
  const uploaded = dataset.kind === "uploaded";
  const interval = dataset.intervalMinutes >= 60 ? `${(dataset.intervalMinutes / 60).toFixed(dataset.intervalMinutes % 60 === 0 ? 0 : 1)} \u0447` : `${dataset.intervalMinutes} \u043C\u0438\u043D`;
  const gapsNote = dataset.gaps > 0 ? `${dataset.gaps} \u0440\u0430\u0437\u0440\u044B\u0432(\u043E\u0432) \u043F\u043E \u0432\u0440\u0435\u043C\u0435\u043D\u0438` : dataset.lastAt !== null ? "\u041F\u0440\u043E\u043F\u0443\u0441\u043A\u043E\u0432 \u043F\u043E \u0432\u0440\u0435\u043C\u0435\u043D\u0438 \u043D\u0435\u0442" : "\u041A\u0430\u043B\u0435\u043D\u0434\u0430\u0440\u043D\u044B\u0435 \u0440\u0430\u0437\u0440\u044B\u0432\u044B \u043D\u0435 \u043F\u0440\u043E\u0432\u0435\u0440\u044F\u043B\u0438\u0441\u044C";
  const built = Number.isFinite(Date.parse(builtAt)) ? Date.parse(builtAt) : null;
  return `<section class="card card--pad" id="data">
    <p class="section__title">\u0414\u0430\u043D\u043D\u044B\u0435 \u0438 \u0438\u0441\u0442\u043E\u0447\u043D\u0438\u043A</p>
    <div class="kpis">
      <div class="kpi"><span class="kpi__label">\u0418\u0441\u0442\u043E\u0447\u043D\u0438\u043A</span><span class="kpi__value kpi__value--small">${escapeHTML(
    dataset.kind === "venue" ? `${venueName(dataset.venue)}, ${dataset.intervalMinutes} \u043C\u0438\u043D` : dataset.kind === "uploaded" ? "\u0412\u0430\u0448 \u0444\u0430\u0439\u043B" : "Binance BTCUSDT (\u0432\u0441\u0442\u0440\u043E\u0435\u043D\u043E)"
  )}</span></div>
      <div class="kpi"><span class="kpi__label">\u0411\u0430\u0440\u043E\u0432</span><span class="kpi__value">${model.bars.toLocaleString("ru-RU")}</span></div>
      <div class="kpi"><span class="kpi__label">\u0428\u0430\u0433</span><span class="kpi__value">${interval}</span></div>
      <div class="kpi"><span class="kpi__label">\u0418\u0437\u043C\u0435\u043D\u0435\u043D\u0438\u0435 \u0437\u0430 \u043F\u0435\u0440\u0438\u043E\u0434</span><span class="kpi__value">${change > 0 ? "+" : "\u2212"}${Math.abs(change).toLocaleString("ru-RU", { minimumFractionDigits: 1, maximumFractionDigits: 1 })}%</span></div>
    </div>
    <dl class="facts">
      <div><dt>\u041F\u043B\u043E\u0449\u0430\u0434\u043A\u0430</dt><dd>${escapeHTML(venueName(dataset.venue))}</dd></div>
      <div><dt>\u0420\u044F\u0434</dt><dd>${escapeHTML(dataset.source)}</dd></div>
      <div><dt>\u041F\u0435\u0440\u0432\u044B\u0439 \u0431\u0430\u0440</dt><dd>${moment(dataset.firstAt)}</dd></div>
      <div><dt>\u041F\u043E\u0441\u043B\u0435\u0434\u043D\u0438\u0439 \u0431\u0430\u0440</dt><dd>${moment(dataset.lastAt)}${dataset.lastAt === null ? "" : " (\u041C\u0421\u041A)"}</dd></div>
      <div><dt>${dataset.kind === "venue" ? "\u041F\u0443\u0431\u043B\u0438\u043A\u0430\u0446\u0438\u044F" : "\u0424\u0430\u0439\u043B"}</dt><dd>${dataset.kind === "venue" ? "\u0431\u0438\u0440\u0436\u0430 \u043E\u0442\u0434\u0430\u0451\u0442 \u043F\u0443\u0431\u043B\u0438\u0447\u043D\u044B\u0435 \u0441\u0432\u0435\u0447\u0438 \u0431\u0435\u0437 \u043A\u043B\u044E\u0447\u0430" : uploaded ? escapeHTML(dataset.label) : "\u2014 \u0432\u0441\u0442\u0440\u043E\u0435\u043D\u043D\u0430\u044F \u0438\u0441\u0442\u043E\u0440\u0438\u044F, \u0444\u0430\u0439\u043B \u043D\u0435 \u0437\u0430\u0433\u0440\u0443\u0436\u0430\u043B\u0441\u044F"}</dd></div>
      <div><dt>${dataset.kind === "venue" ? "\u041F\u043E\u043B\u0443\u0447\u0435\u043D\u043E \u0441 \u0431\u0438\u0440\u0436\u0438" : "\u0417\u0430\u0433\u0440\u0443\u0436\u0435\u043D"}</dt><dd>${dataset.uploadedAt ? moment(Date.parse(dataset.uploadedAt)) : "\u2014"}</dd></div>
      <div><dt>\u041C\u043E\u0434\u0435\u043B\u044C \u0441\u043E\u0431\u0440\u0430\u043D\u0430</dt><dd>${moment(built)}</dd></div>
      <div><dt>\u0426\u0435\u043B\u043E\u0441\u0442\u043D\u043E\u0441\u0442\u044C</dt><dd>${gapsNote}</dd></div>
    </dl>
    <p class="status ${age.tone}">${escapeHTML(age.text)}</p>
    ${refreshNote(refresh)}
    ${diagnosticsBlock(refresh)}
    <form method="post" action="refresh" class="actions" id="refresh-form">
      <button class="btn-primary" type="submit">\u041E\u0431\u043D\u043E\u0432\u0438\u0442\u044C \u0441 OKX \u0441\u0435\u0439\u0447\u0430\u0441</button>
      <span class="hint hint--inline">\u041F\u0440\u0438 \u043E\u0442\u043A\u0440\u044B\u0442\u0438\u0438 \u043F\u0440\u0438\u043B\u043E\u0436\u0435\u043D\u0438\u0435 \u043E\u0431\u043D\u043E\u0432\u043B\u044F\u0435\u0442\u0441\u044F \u0441\u0430\u043C\u043E</span>
    </form>
    <form class="stack" method="post" action="data" enctype="multipart/form-data" id="data-form">
      <input type="hidden" name="action" value="upload" />
      <label class="field"><span class="field__label">\u0421\u0432\u043E\u0439 \u0444\u0430\u0439\u043B: CSV \u0441 \u0446\u0435\u043D\u0430\u043C\u0438 \u0437\u0430\u043A\u0440\u044B\u0442\u0438\u044F</span><input type="file" name="file" accept=".csv,.txt,text/csv,text/plain" required /></label>
      <p class="actions"><button class="btn-primary" type="submit">\u0417\u0430\u0433\u0440\u0443\u0437\u0438\u0442\u044C \u0438 \u043F\u0435\u0440\u0435\u0441\u043E\u0431\u0440\u0430\u0442\u044C</button></p>
    </form>
    ${uploaded ? `<form method="post" action="data"><input type="hidden" name="action" value="reset" /><button class="btn-danger" type="submit">\u0412\u0435\u0440\u043D\u0443\u0442\u044C \u0432\u0441\u0442\u0440\u043E\u0435\u043D\u043D\u0443\u044E \u0438\u0441\u0442\u043E\u0440\u0438\u044E</button></form>` : ""}
    <p class="hint">\u0424\u043E\u0440\u043C\u0430\u0442: \u043A\u043E\u043B\u043E\u043D\u043A\u0430 <code>close</code> \u0438\u043B\u0438 \u0441\u0442\u0430\u043D\u0434\u0430\u0440\u0442\u043D\u0430\u044F \u0441\u0432\u0435\u0447\u0430 open/high/low/close, \u0440\u0430\u0437\u0434\u0435\u043B\u0438\u0442\u0435\u043B\u044C \u2014 \u0437\u0430\u043F\u044F\u0442\u0430\u044F, \u0442\u043E\u0447\u043A\u0430 \u0441 \u0437\u0430\u043F\u044F\u0442\u043E\u0439 \u0438\u043B\u0438 \u0442\u0430\u0431\u0443\u043B\u044F\u0446\u0438\u044F. \u041D\u0435 \u043C\u0435\u043D\u044C\u0448\u0435 1200 \u043D\u0430\u0431\u043B\u044E\u0434\u0435\u043D\u0438\u0439. \u0412\u0440\u0435\u043C\u044F \u043D\u0435\u043E\u0431\u044F\u0437\u0430\u0442\u0435\u043B\u044C\u043D\u043E: \u0431\u0435\u0437 \u043D\u0435\u0433\u043E \u043C\u043E\u0434\u0435\u043B\u044C \u0432\u0441\u0451 \u0440\u0430\u0432\u043D\u043E \u0441\u0442\u0440\u043E\u0438\u0442\u0441\u044F, \u043D\u043E \u0441\u0432\u0435\u0436\u0435\u0441\u0442\u044C \u0440\u044F\u0434\u0430 \u043D\u0435 \u043F\u0440\u043E\u0432\u0435\u0440\u044F\u0435\u0442\u0441\u044F. \u041E\u0431\u043D\u043E\u0432\u043B\u0435\u043D\u0438\u0435 \u0438\u0434\u0451\u0442 \u0441 \u043F\u0443\u0431\u043B\u0438\u0447\u043D\u044B\u0445 \u0441\u0432\u0435\u0447\u0435\u0439 OKX \u043F\u0440\u0438 \u043E\u0442\u043A\u0440\u044B\u0442\u0438\u0438 \u044D\u043A\u0440\u0430\u043D\u0430; \u0441\u0432\u043E\u0439 \u0444\u0430\u0439\u043B \u043E\u0441\u0442\u0430\u0451\u0442\u0441\u044F \u0437\u0430\u043F\u0430\u0441\u043D\u044B\u043C \u043F\u0443\u0442\u0451\u043C \u0438 \u0437\u0430\u043C\u0435\u043D\u044F\u0435\u0442 \u0440\u044F\u0434 \u0434\u043E \u0441\u043B\u0435\u0434\u0443\u044E\u0449\u0435\u0433\u043E \u043E\u0431\u043D\u043E\u0432\u043B\u0435\u043D\u0438\u044F \u0441 \u0431\u0438\u0440\u0436\u0438.</p>
  </section>`;
}
function diagnosticsBlock(refresh) {
  const diag = diagnoseSource();
  const lastUrl = refresh?.url ?? refreshState().lastUrl;
  const origin = diag.baseSource === "env" ? '<span class="badge badge--accent">\u0430\u0434\u0440\u0435\u0441 \u0437\u0430\u0434\u0430\u043D \u043E\u043A\u0440\u0443\u0436\u0435\u043D\u0438\u0435\u043C</span>' : '<span class="badge">\u0430\u0434\u0440\u0435\u0441 \u0438\u0437 \u0441\u0431\u043E\u0440\u043A\u0438</span>';
  const warnings = diag.warnings.map((text) => `<li>${escapeHTML(text)}</li>`).join("");
  return `<details class="diag">
    <summary>\u0414\u0438\u0430\u0433\u043D\u043E\u0441\u0442\u0438\u043A\u0430 \u0438\u0441\u0442\u043E\u0447\u043D\u0438\u043A\u0430</summary>
    <dl class="facts">
      <div><dt>\u0410\u0434\u0440\u0435\u0441 \u0437\u0430\u043F\u0440\u043E\u0441\u0430</dt><dd><code>${escapeHTML(diag.base)}</code> ${origin}</dd></div>
      <div><dt>\u041F\u0443\u0442\u044C</dt><dd><code>/api/v5/market/history-candles</code>, limit ${OKX.pageLimit}</dd></div>
      <div><dt>\u0412\u044B\u0445\u043E\u0434 \u0432 \u0441\u0435\u0442\u044C</dt><dd>${escapeHTML(diag.networkText)}</dd></div>
      <div><dt>\u041F\u043E\u0441\u043B\u0435\u0434\u043D\u0438\u0439 \u0437\u0430\u043F\u0440\u043E\u0441</dt><dd>${lastUrl === null ? "\u0435\u0449\u0451 \u043D\u0435 \u0431\u044B\u043B\u043E" : `<code>${escapeHTML(lastUrl)}</code>`}</dd></div>
    </dl>
    ${warnings === "" ? "" : `<ul class="cautions">${warnings}</ul>`}
    <p class="hint">\u041F\u043E\u043B\u0435 \u0434\u043E\u043C\u0435\u043D\u043E\u0432 \u0432 \u043A\u0430\u0440\u0442\u043E\u0447\u043A\u0435 \u043F\u0440\u0438\u043B\u043E\u0436\u0435\u043D\u0438\u044F \u2014 \u044D\u0442\u043E \u0441\u043F\u0438\u0441\u043E\u043A \u0440\u0430\u0437\u0440\u0435\u0448\u0451\u043D\u043D\u044B\u0445 \u0430\u0434\u0440\u0435\u0441\u043E\u0432 (\xAB\u0412\u043D\u0435\u0448\u043D\u0438\u0435 \u043F\u043E\u0434\u043A\u043B\u044E\u0447\u0435\u043D\u0438\u044F\xBB), \u0430 \u043D\u0435 \u0430\u0434\u0440\u0435\u0441 \u0437\u0430\u043F\u0440\u043E\u0441\u0430. \u041F\u0440\u0438\u043B\u043E\u0436\u0435\u043D\u0438\u0435 \u0447\u0438\u0442\u0430\u0435\u0442 \u043F\u0443\u0431\u043B\u0438\u0447\u043D\u044B\u0435 \u0441\u0432\u0435\u0447\u0438 OKX \u043F\u043E \u0430\u0434\u0440\u0435\u0441\u0443 \u0432\u044B\u0448\u0435; \u043F\u043E\u0434\u043C\u0435\u043D\u0438\u0442\u044C \u0435\u0433\u043E \u043C\u043E\u0436\u0435\u0442 \u0442\u043E\u043B\u044C\u043A\u043E \u043F\u0435\u0440\u0435\u043C\u0435\u043D\u043D\u0430\u044F \u043E\u043A\u0440\u0443\u0436\u0435\u043D\u0438\u044F APP_OKX_BASE.</p>
  </details>`;
}
function refreshNote(refresh) {
  if (!refresh) return "";
  if (refresh.outcome === "failed") {
    const reason = refresh.message.replace(/[.\s]+$/, "");
    return `<p class="status status--error">\u0411\u0438\u0440\u0436\u0430 \u043D\u0435\u0434\u043E\u0441\u0442\u0443\u043F\u043D\u0430: ${escapeHTML(reason)}. \u0420\u0430\u0441\u0447\u0451\u0442 \u0438\u0434\u0451\u0442 \u043F\u043E \u0441\u043E\u0445\u0440\u0430\u043D\u0451\u043D\u043D\u043E\u043C\u0443 \u0440\u044F\u0434\u0443.</p>`;
  }
  if (refresh.outcome === "pending") {
    return `<p class="status status--warn">${escapeHTML(refresh.message)}</p>`;
  }
  if (refresh.outcome === "updated" || refresh.outcome === "replaced") {
    return `<p class="status status--ok">${escapeHTML(refresh.message)}</p>`;
  }
  return "";
}
function disclaimer() {
  return `<section class="card card--pad note">
    <p class="note__title">\u0427\u0442\u043E \u0437\u0434\u0435\u0441\u044C \u043C\u043E\u0436\u043D\u043E \u0438 \u0447\u0435\u0433\u043E \u043D\u0435\u043B\u044C\u0437\u044F \u0436\u0434\u0430\u0442\u044C</p>
    <p>\u0412\u0435\u0440\u043E\u044F\u0442\u043D\u043E\u0441\u0442\u0438 \u0441\u0447\u0438\u0442\u0430\u044E\u0442\u0441\u044F \u043F\u043E \u0438\u0441\u0442\u043E\u0440\u0438\u0447\u0435\u0441\u043A\u0438\u043C \u0445\u0432\u043E\u0441\u0442\u0430\u043C BTC \u0438 \u0441\u0440\u0430\u0432\u043D\u0438\u0432\u0430\u044E\u0442\u0441\u044F \u0441 \u0446\u0435\u043D\u043E\u0439 \u0432\u0445\u043E\u0434\u0430. \u042D\u0442\u043E \u043E\u0446\u0435\u043D\u043A\u0430 \u0432\u0435\u0440\u043E\u044F\u0442\u043D\u043E\u0441\u0442\u0438, \u0430 \u043D\u0435 \u043F\u0440\u0435\u0434\u0441\u043A\u0430\u0437\u0430\u043D\u0438\u0435: \u043C\u043E\u0434\u0435\u043B\u044C \u043D\u0435 \u0437\u043D\u0430\u0435\u0442 \u043D\u043E\u0432\u043E\u0441\u0442\u0435\u0439, \u043B\u0438\u043A\u0432\u0438\u0434\u043D\u043E\u0441\u0442\u0438 \u0438 \u043A\u043E\u043C\u0438\u0441\u0441\u0438\u0439 \u043A\u043E\u043D\u043A\u0440\u0435\u0442\u043D\u043E\u0439 \u043F\u043B\u043E\u0449\u0430\u0434\u043A\u0438, \u0430 \u0440\u0435\u0434\u043A\u043E\u0435 \u0441\u043E\u0431\u044B\u0442\u0438\u0435 \u043D\u0430 \u043A\u043E\u0440\u043E\u0442\u043A\u043E\u043C \u043E\u0442\u0440\u0435\u0437\u043A\u0435 \u0438\u0441\u0442\u043E\u0440\u0438\u0438 \u043C\u043E\u0436\u0435\u0442 \u0432\u0441\u0442\u0440\u0435\u0442\u0438\u0442\u044C\u0441\u044F \u043E\u0434\u0438\u043D \u0440\u0430\u0437. \u0414\u043E\u0445\u043E\u0434\u043D\u043E\u0441\u0442\u044C \xAB$1 262 \u0432 \u0434\u0435\u043D\u044C\xBB \u0438\u0437 \u043E\u043F\u0438\u0441\u0430\u043D\u0438\u044F \u043F\u0440\u0438\u043B\u043E\u0436\u0435\u043D\u0438\u0435 \u043D\u0435 \u0432\u043E\u0441\u043F\u0440\u043E\u0438\u0437\u0432\u043E\u0434\u0438\u0442 \u0438 \u043D\u0435 \u043E\u0431\u0435\u0449\u0430\u0435\u0442.</p>
  </section>`;
}
function modelSummary(model) {
  const regimes = model.regimes.map(
    (regime) => `<tr>
        <td>${escapeHTML(regime.label)}</td>
        <td class="num col-optional">${regime.bars}</td>
        <td class="num">${pct(regime.up.threshold, 3)}</td>
        <td class="num">${regime.up.gpd ? regime.up.xi.toFixed(2) : "\u2014"}</td>
        <td class="num">${regime.down.gpd ? regime.down.xi.toFixed(2) : "\u2014"}</td>
      </tr>`
  ).join("");
  return `<section class="card card--pad" id="model">
    <p class="section__title">\u041A\u0430\u043A \u043F\u043E\u0441\u0442\u0440\u043E\u0435\u043D\u0430 \u043C\u043E\u0434\u0435\u043B\u044C</p>
    <div class="kpis">
      <div class="kpi"><span class="kpi__label">\u0426\u0435\u043D\u0430 \u043F\u043E\u0441\u043B\u0435\u0434\u043D\u0435\u0433\u043E \u0431\u0430\u0440\u0430</span><span class="kpi__value">$${price(model.lastPrice)}</span></div>
      <div class="kpi"><span class="kpi__label">\u0412\u043E\u043B\u0430\u0442\u0438\u043B\u044C\u043D\u043E\u0441\u0442\u044C \u0434\u043D\u044F</span><span class="kpi__value">${pct(model.dailyVol, 2)}</span></div>
      <div class="kpi"><span class="kpi__label">\u0420\u0435\u0436\u0438\u043C \u0440\u044B\u043D\u043A\u0430</span><span class="kpi__value">${regimeBadge(model.currentRegime)}</span></div>
      <div class="kpi"><span class="kpi__label">\u041A\u0443\u0440\u0442\u043E\u0437\u0438\u0441</span><span class="kpi__value">${model.kurtosis.toFixed(1)}</span></div>
    </div>
    <svg class="spark" viewBox="0 0 300 64" preserveAspectRatio="none" role="img" aria-label="\u041F\u043E\u0441\u043B\u0435\u0434\u043D\u0438\u0435 96 \u0431\u0430\u0440\u043E\u0432 \u0430\u043A\u0442\u0438\u0432\u043D\u043E\u0433\u043E \u0440\u044F\u0434\u0430 BTC">
      <path d="${model.sparkArea}" class="spark__area"></path>
      <path d="${model.sparkline}" class="spark__line"></path>
    </svg>
    <div class="table-wrap">
      <table>
        <thead><tr><th>\u0420\u0435\u0436\u0438\u043C</th><th class="num col-optional">\u0411\u0430\u0440\u043E\u0432</th><th class="num">\u041F\u043E\u0440\u043E\u0433 u</th><th class="num"><span class="label-full">\u03BE \u0440\u043E\u0441\u0442\u0430</span><span class="label-short">\u03BE\u2191</span></th><th class="num"><span class="label-full">\u03BE \u043F\u0430\u0434\u0435\u043D\u0438\u044F</span><span class="label-short">\u03BE\u2193</span></th></tr></thead>
        <tbody>${regimes}</tbody>
      </table>
    </div>
    <p class="hint">\u041F\u043E\u0440\u043E\u0433 u \u2014 90-\u0439 \u043F\u0440\u043E\u0446\u0435\u043D\u0442\u0438\u043B\u044C \u043D\u0430\u043F\u0440\u0430\u0432\u043B\u0435\u043D\u043D\u044B\u0445 \u0434\u043E\u0445\u043E\u0434\u043D\u043E\u0441\u0442\u0435\u0439 \u0440\u0435\u0436\u0438\u043C\u0430. \u03BE \u0432\u044B\u0448\u0435 \u043D\u0443\u043B\u044F \u043E\u0437\u043D\u0430\u0447\u0430\u0435\u0442 \u0442\u044F\u0436\u0451\u043B\u044B\u0439 \u0445\u0432\u043E\u0441\u0442: \u0440\u0435\u0434\u043A\u0438\u0435 \u0434\u0432\u0438\u0436\u0435\u043D\u0438\u044F \u0441\u043B\u0443\u0447\u0430\u044E\u0442\u0441\u044F \u0447\u0430\u0449\u0435, \u0447\u0435\u043C \u0434\u0430\u0451\u0442 \u043D\u043E\u0440\u043C\u0430\u043B\u044C\u043D\u043E\u0435 \u0440\u0430\u0441\u043F\u0440\u0435\u0434\u0435\u043B\u0435\u043D\u0438\u0435. \u0423 \u043D\u043E\u0440\u043C\u0430\u043B\u044C\u043D\u043E\u0433\u043E \u0440\u0430\u0441\u043F\u0440\u0435\u0434\u0435\u043B\u0435\u043D\u0438\u044F \u043A\u0443\u0440\u0442\u043E\u0437\u0438\u0441 3, \u0443 BTC \u043E\u043D \u043D\u0430 \u043F\u043E\u0440\u044F\u0434\u043E\u043A \u0432\u044B\u0448\u0435.</p>
  </section>`;
}
function resultCard(view) {
  if (view.error || !view.result) {
    return `<section class="card card--pad" id="result" aria-live="polite">
      <p class="status status--error">${escapeHTML(view.error ?? "\u041D\u0435\u0442 \u0440\u0430\u0441\u0447\u0451\u0442\u0430")}</p>
    </section>`;
  }
  const result = view.result;
  const bestTone = result.hasEdge ? "status--ok" : "status--error";
  const bestText = result.hasEdge ? `\u041F\u0435\u0440\u0435\u0432\u0435\u0441 \u043D\u0430 \u0441\u0442\u043E\u0440\u043E\u043D\u0435 ${result.best.label}: ${signedPct(result.best.edge)}` : "\u041F\u0435\u0440\u0435\u0432\u0435\u0441\u0430 \u043D\u0435\u0442: \u0446\u0435\u043D\u0430 \u0438 \u0438\u0437\u0434\u0435\u0440\u0436\u043A\u0438 \u0441\u044A\u0435\u0434\u0430\u044E\u0442 \u043F\u0440\u0435\u0438\u043C\u0443\u0449\u0435\u0441\u0442\u0432\u043E \u043C\u043E\u0434\u0435\u043B\u0438";
  const rows = [result.up, result.down].map(
    (side) => `<tr>
        <td data-label="\u0421\u0442\u043E\u0440\u043E\u043D\u0430"><strong>${side.label}</strong></td>
        <td class="num" data-label="\u0426\u0435\u043D\u0430">${price(side.price, 3)}</td>
        <td class="num" data-label="\u0421 \u0438\u0437\u0434\u0435\u0440\u0436\u043A\u0430\u043C\u0438">${price(side.breakeven, 3)}</td>
        <td class="num" data-label="\u0412\u0435\u0440\u043E\u044F\u0442\u043D\u043E\u0441\u0442\u044C \u043C\u043E\u0434\u0435\u043B\u0438">${pct(side.modelProbability)}</td>
        <td class="num" data-label="\u041F\u0435\u0440\u0435\u0432\u0435\u0441">${signedPct(side.edge)}</td>
        <td class="num" data-label="\u0412\u044B\u043F\u043B\u0430\u0442\u0430 \u043A \u0446\u0435\u043D\u0435">${side.payoutRatio.toFixed(2)}</td>
      </tr>`
  ).join("");
  return `<section class="card card--pad" id="result" aria-live="polite">
    <p class="section__title">\u0420\u0435\u0437\u0443\u043B\u044C\u0442\u0430\u0442</p>
    <div class="kpis">
      <div class="kpi"><span class="kpi__label">\u0412\u0435\u0440\u043E\u044F\u0442\u043D\u043E\u0441\u0442\u044C Up (\u043C\u043E\u0434\u0435\u043B\u044C)</span><span class="kpi__value">${pct(result.up.modelProbability)}</span></div>
      <div class="kpi"><span class="kpi__label">\u0412\u0435\u0440\u043E\u044F\u0442\u043D\u043E\u0441\u0442\u044C Down (\u043C\u043E\u0434\u0435\u043B\u044C)</span><span class="kpi__value">${pct(result.down.modelProbability)}</span></div>
      <div class="kpi"><span class="kpi__label">\u0420\u044B\u043D\u043E\u043A \u043F\u043B\u0430\u0442\u0438\u0442 \u0437\u0430 Up</span><span class="kpi__value">${price(result.input.priceUp, 3)}</span></div>
      <div class="kpi"><span class="kpi__label">\u0421\u0434\u0432\u0438\u0433 \u0441\u0442\u0440\u0430\u0439\u043A\u0430</span><span class="kpi__value">${signedPercent(result.movePercent)}</span></div>
    </div>
    <div class="table-wrap table-wrap--cards">
      <table>
        <thead><tr><th>\u0421\u0442\u043E\u0440\u043E\u043D\u0430</th><th class="num">\u0426\u0435\u043D\u0430</th><th class="num">\u0421 \u0438\u0437\u0434\u0435\u0440\u0436\u043A\u0430\u043C\u0438</th><th class="num">\u041C\u043E\u0434\u0435\u043B\u044C</th><th class="num">\u041F\u0435\u0440\u0435\u0432\u0435\u0441</th><th class="num">\u0412\u044B\u043F\u043B\u0430\u0442\u0430 \u043A \u0446\u0435\u043D\u0435</th></tr></thead>
        <tbody>${rows}</tbody>
      </table>
    </div>
    <p class="status ${bestTone}">${bestText}</p>
    <div class="kpis">
      <div class="kpi"><span class="kpi__label">\u041E\u0436\u0438\u0434\u0430\u043D\u0438\u0435 \u0441\u0434\u0435\u043B\u043A\u0438</span><span class="kpi__value">${result.expectedProfit >= 0 ? "+" : "\u2212"}$${money(Math.abs(result.expectedProfit))}</span></div>
      <div class="kpi"><span class="kpi__label">\u0414\u043E\u043B\u044F \u041A\u0435\u043B\u043B\u0438 (\xF74)</span><span class="kpi__value">${pct(result.kellyShare)}</span></div>
      <div class="kpi"><span class="kpi__label">\u0420\u0435\u0436\u0438\u043C</span><span class="kpi__value kpi__value--small">${escapeHTML(result.probabilities.regimeLabel)}</span></div>
    </div>
    <p class="hint">\u041E\u0436\u0438\u0434\u0430\u043D\u0438\u0435 \u2014 \u0434\u043E\u043B\u044F \u0441\u0442\u0430\u0432\u043A\u0438, \u0443\u043C\u043D\u043E\u0436\u0435\u043D\u043D\u0430\u044F \u043D\u0430 \u0440\u0430\u0437\u043D\u043E\u0441\u0442\u044C \u0432\u0435\u0440\u043E\u044F\u0442\u043D\u043E\u0441\u0442\u0435\u0439; \u043E\u043D\u043E \u043D\u0435 \u043E\u0431\u0435\u0449\u0430\u0435\u0442 \u0438\u0441\u0445\u043E\u0434 \u043E\u0442\u0434\u0435\u043B\u044C\u043D\u043E\u0439 \u0441\u0434\u0435\u043B\u043A\u0438. \u0414\u043E\u043B\u044F \u041A\u0435\u043B\u043B\u0438 \u0443\u043C\u0435\u043D\u044C\u0448\u0435\u043D\u0430 \u0432\u0447\u0435\u0442\u0432\u0435\u0440\u043E: \u043C\u043E\u0434\u0435\u043B\u044C \u0437\u043D\u0430\u0435\u0442 \u043C\u0435\u043D\u044C\u0448\u0435, \u0447\u0435\u043C \u0440\u044B\u043D\u043E\u043A.</p>
  </section>`;
}
function chartHref(view, timeframe, depth) {
  const query = new URLSearchParams();
  query.set("tf", timeframe);
  query.set("depth", String(depth));
  query.set("spot", String(view.spot));
  query.set("strike", String(view.strike));
  query.set("price", String(view.priceUp));
  query.set("costs", String(view.costPoints));
  query.set("stake", String(view.stake));
  return `?${query.toString()}#chart`;
}
function chartCard(view, chart) {
  if (!chart) return "";
  const timeframe = TIMEFRAMES.find((frame) => frame.id === chart.timeframe) ?? TIMEFRAMES[0];
  const built = buildChart({
    candles: chart.candles,
    spot: view.spot > 0 ? view.spot : null,
    strike: view.strike > 0 ? view.strike : null,
    intervalMinutes: timeframe ? timeframe.minutes : 15,
    timeKnown: chart.timeKnown
  });
  const first = chart.candles[0] ?? null;
  const last = chart.candles[chart.candles.length - 1] ?? null;
  const change = first && last && first.open > 0 ? (last.close / first.open - 1) * 100 : 0;
  const high = built.high;
  const low = built.low;
  const candles = chart.candles.length;
  const timeframeLinks = TIMEFRAMES.map((frame) => {
    const active = frame.id === chart.timeframe;
    return `<a class="chip${active ? " chip--active" : ""}" href="${chartHref(view, frame.id, chart.depth)}"${active ? ' aria-current="true"' : ""}>${escapeHTML(frame.label)}</a>`;
  }).join("");
  const depthLinks = DEPTHS.map((depth) => {
    const active = depth === chart.depth;
    return `<a class="chip${active ? " chip--active" : ""}" href="${chartHref(view, chart.timeframe, depth)}"${active ? ' aria-current="true"' : ""}>${depth}</a>`;
  }).join("");
  const sourceNote = chart.realOhlc ? `\u0421\u0432\u0435\u0447\u0438 \u0441 \u043F\u043B\u043E\u0449\u0430\u0434\u043A\u0438: open, high, low, close \u043A\u0430\u0436\u0434\u043E\u0433\u043E \u0431\u0430\u0440\u0430 \u2014 \u0442\u0435\u043D\u0438 \u043D\u0430\u0441\u0442\u043E\u044F\u0449\u0438\u0435.` : `\u0412 \u0440\u044F\u0434\u0443 \u0442\u043E\u043B\u044C\u043A\u043E \u0446\u0435\u043D\u044B \u0437\u0430\u043A\u0440\u044B\u0442\u0438\u044F: \u0442\u0435\u043B\u043E \u0441\u0432\u0435\u0447\u0438 \u0438\u0434\u0451\u0442 \u043E\u0442 \u043F\u0440\u043E\u0448\u043B\u043E\u0433\u043E \u0437\u0430\u043A\u0440\u044B\u0442\u0438\u044F \u043A \u0442\u0435\u043A\u0443\u0449\u0435\u043C\u0443, \u0442\u0435\u043D\u0438 \u0441\u043E\u0432\u043F\u0430\u0434\u0430\u044E\u0442 \u0441 \u043A\u0440\u0430\u044F\u043C\u0438 \u0442\u0435\u043B\u0430. \u0417\u0430\u0433\u0440\u0443\u0437\u0438\u0442\u0435 CSV \u0441 \u043A\u043E\u043B\u043E\u043D\u043A\u0430\u043C\u0438 open/high/low/close, \u0447\u0442\u043E\u0431\u044B \u0443\u0432\u0438\u0434\u0435\u0442\u044C \u043D\u0430\u0441\u0442\u043E\u044F\u0449\u0438\u0439 \u0440\u0430\u0437\u043C\u0430\u0445.`;
  const visibleFrom = first ? chart.timeKnown ? fullLabel(first.openTime) : "\u0431\u0430\u0440 1" : "\u2014";
  const visibleTo = last ? chart.timeKnown ? fullLabel(last.openTime) : `\u0431\u0430\u0440 ${chart.candles.length}` : "\u2014";
  const windowCaption = chart.timeKnown ? `\u041E\u043A\u043D\u043E: ${escapeHTML(visibleFrom)} \u2014 ${escapeHTML(visibleTo)}.` : `\u041E\u043A\u043D\u043E: \u043F\u043E\u0441\u043B\u0435\u0434\u043D\u0438\u0435 ${chart.candles.length} \u0431\u0430\u0440\u043E\u0432; \u0432 \u0444\u0430\u0439\u043B\u0435 \u043D\u0435\u0442 \u043A\u043E\u043B\u043E\u043D\u043A\u0438 \u0432\u0440\u0435\u043C\u0435\u043D\u0438.`;
  return `<section class="card card--pad" id="chart">
    <p class="section__title">\u0413\u0440\u0430\u0444\u0438\u043A BTC</p>
    <div class="kpis">
      <div class="kpi"><span class="kpi__label">\u0421\u0432\u0435\u0447\u0435\u0439 \u043D\u0430 \u044D\u043A\u0440\u0430\u043D\u0435</span><span class="kpi__value">${candles}</span></div>
      <div class="kpi"><span class="kpi__label">\u0414\u0438\u0430\u043F\u0430\u0437\u043E\u043D \u043E\u043A\u043D\u0430</span><span class="kpi__value kpi__value--small">$${price(low, 0)} \u2013 $${price(high, 0)}</span></div>
      <div class="kpi"><span class="kpi__label">\u0418\u0437\u043C\u0435\u043D\u0435\u043D\u0438\u0435 \u0437\u0430 \u043E\u043A\u043D\u043E</span><span class="kpi__value">${change > 0 ? "+" : change < 0 ? "\u2212" : ""}${Math.abs(change).toLocaleString("ru-RU", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}%</span></div>
      <div class="kpi"><span class="kpi__label">\u0418\u043D\u0442\u0435\u0440\u0432\u0430\u043B</span><span class="kpi__value kpi__value--small">${escapeHTML(intervalLabel(timeframe ? timeframe.minutes : 15))}</span></div>
    </div>
    <div class="chart__controls">
      <div class="chart__group" role="group" aria-label="\u0422\u0430\u0439\u043C\u0444\u0440\u0435\u0439\u043C">${timeframeLinks}</div>
      <div class="chart__group" role="group" aria-label="\u0421\u043A\u043E\u043B\u044C\u043A\u043E \u0441\u0432\u0435\u0447\u0435\u0439 \u043F\u043E\u043A\u0430\u0437\u0430\u0442\u044C">${depthLinks}</div>
    </div>
    <div class="chart" data-chart>
      ${built.svg}
      <div class="chart__tip" data-chart-tip hidden></div>
    </div>
    <p class="hint hint--inline">${windowCaption} \u0412\u0441\u0435\u0433\u043E \u0432 \u0440\u044F\u0434\u0443 ${chart.totalBars.toLocaleString("ru-RU")} \u0431\u0430\u0440\u043E\u0432.</p>
    <p class="hint">${escapeHTML(sourceNote)} \u041B\u0438\u043D\u0438\u044F \xAB\u0441\u043F\u043E\u0442\xBB \u2014 \u0446\u0435\u043D\u0430 \u043F\u043E\u0441\u043B\u0435\u0434\u043D\u0435\u0433\u043E \u0437\u0430\u043A\u0440\u044B\u0442\u0438\u044F, \u043B\u0438\u043D\u0438\u044F \xAB\u0441\u0442\u0440\u0430\u0439\u043A\xBB \u2014 \u043F\u043E\u0440\u043E\u0433 \u0438\u0437 \u043A\u0430\u043B\u044C\u043A\u0443\u043B\u044F\u0442\u043E\u0440\u0430. \u041D\u0430\u0432\u0435\u0434\u0438\u0442\u0435 \u043A\u0443\u0440\u0441\u043E\u0440 \u0438\u043B\u0438 \u043A\u043E\u0441\u043D\u0438\u0442\u0435\u0441\u044C \u0441\u0432\u0435\u0447\u0438, \u0447\u0442\u043E\u0431\u044B \u0443\u0432\u0438\u0434\u0435\u0442\u044C O/H/L/C.</p>
  </section>`;
}
var fix = (value, digits) => value.toLocaleString("ru-RU", { minimumFractionDigits: digits, maximumFractionDigits: digits });
function adviceGauge(advice) {
  const clamp = (value) => Math.min(Math.max(value, 0), 1);
  const percent = (value) => `${(clamp(value) * 100).toFixed(1)}%`;
  const upEdge = advice.thresholds.upEntry === null ? 0 : clamp(advice.thresholds.upEntry);
  const downEdge = advice.thresholds.downEntry === null ? 1 : clamp(advice.thresholds.downEntry);
  const price2 = clamp(advice.marketPrice);
  const fair = clamp(advice.fairPrice);
  const upWidth = advice.thresholds.upEntry === null ? 0 : upEdge;
  const bandLeft = advice.thresholds.upEntry === null ? 0 : upEdge;
  const bandRight = advice.thresholds.downEntry === null ? 1 : downEdge;
  const bandWidth = Math.max(0, bandRight - bandLeft);
  const downWidth = Math.max(0, 1 - bandRight);
  return `<div class="gauge" role="img" aria-label="\u0428\u043A\u0430\u043B\u0430 \u0446\u0435\u043D\u044B Up: \u0442\u043E\u0440\u0433\u043E\u0432\u044B\u0435 \u0437\u043E\u043D\u044B \u0438 \u043F\u043E\u043B\u043E\u0441\u0430 \u043E\u0436\u0438\u0434\u0430\u043D\u0438\u044F">
    <div class="gauge__track">
      <span class="gauge__zone gauge__zone--up" style="left:0;width:${(upWidth * 100).toFixed(2)}%"></span>
      <span class="gauge__zone gauge__zone--wait" style="left:${(bandLeft * 100).toFixed(2)}%;width:${(bandWidth * 100).toFixed(2)}%"></span>
      <span class="gauge__zone gauge__zone--down" style="left:${(bandRight * 100).toFixed(2)}%;width:${(downWidth * 100).toFixed(2)}%"></span>
      <span class="gauge__mark gauge__mark--fair" style="left:${percent(fair)}"></span>
      <span class="gauge__mark gauge__mark--price" style="left:${percent(price2)}">
        <span class="gauge__bubble">${fix(price2, 2)}</span>
      </span>
    </div>
    <div class="gauge__labels">
      <span>0 \u2014 Up \u0434\u0451\u0448\u0435\u0432\u043E</span>
      <span class="gauge__band-label">\u043F\u043E\u043B\u043E\u0441\u0430 \u043E\u0436\u0438\u0434\u0430\u043D\u0438\u044F ${fix(advice.thresholds.band * 100, 1)} \u043F.\u043F.</span>
      <span>Up \u0434\u043E\u0440\u043E\u0433\u043E \u2014 1</span>
    </div>
  </div>`;
}
function verdictTone(advice) {
  if (advice.verdict === "up") return { badge: "badge--success", title: "\u041F\u043E\u043A\u0443\u043F\u0430\u0442\u044C Up \u2014 \u0441\u0442\u0430\u0432\u043A\u0430 \u043D\u0430 \u0440\u043E\u0441\u0442 BTC" };
  if (advice.verdict === "down") return { badge: "badge--danger", title: "\u041F\u043E\u043A\u0443\u043F\u0430\u0442\u044C Down \u2014 \u0441\u0442\u0430\u0432\u043A\u0430 \u043D\u0430 \u043F\u0430\u0434\u0435\u043D\u0438\u0435 BTC" };
  return { badge: "", title: "\u0416\u0434\u0430\u0442\u044C \u2014 \u0432\u0445\u043E\u0434\u0438\u0442\u044C \u043D\u0435\u0432\u044B\u0433\u043E\u0434\u043D\u043E" };
}
var CONFIDENCE_LABELS = {
  high: "\u043E\u0446\u0435\u043D\u043A\u0430 \u0443\u0441\u0442\u043E\u0439\u0447\u0438\u0432\u0430",
  medium: "\u043E\u0446\u0435\u043D\u043A\u0430 \u0440\u0430\u0431\u043E\u0447\u0430\u044F",
  low: "\u043E\u0446\u0435\u043D\u043A\u0430 \u0433\u0440\u0443\u0431\u0430\u044F"
};
function adviceCard(advice) {
  if (!advice) return "";
  const tone = verdictTone(advice);
  const sideLabel = advice.side === "up" ? "Up" : advice.side === "down" ? "Down" : null;
  const kpis = sideLabel ? `<div class="kpis">
        <div class="kpi"><span class="kpi__label">\u0426\u0435\u043D\u0430 ${sideLabel} \u043D\u0430 \u0440\u044B\u043D\u043A\u0435</span><span class="kpi__value">${fix(advice.marketPrice, 3)}</span></div>
        <div class="kpi"><span class="kpi__label">\u0421\u043F\u0440\u0430\u0432\u0435\u0434\u043B\u0438\u0432\u0430\u044F \u0446\u0435\u043D\u0430 \u043F\u043E \u043C\u043E\u0434\u0435\u043B\u0438</span><span class="kpi__value">${fix(advice.fairPrice, 3)}</span></div>
        <div class="kpi"><span class="kpi__label">\u041F\u0435\u0440\u0435\u0432\u0435\u0441 \u043F\u043E\u0441\u043B\u0435 \u0438\u0437\u0434\u0435\u0440\u0436\u0435\u043A</span><span class="kpi__value kpi__value--plain">${signedPct(advice.edge)}</span></div>
        <div class="kpi"><span class="kpi__label">\u0414\u043E\u0445\u043E\u0434 \u0434\u043E \u0446\u0435\u043B\u0438</span><span class="kpi__value">${advice.marketPrice > 0 ? `+${fix((advice.fairPrice / advice.marketPrice - 1) * 100, 1)}%` : "\u2014"}</span></div>
      </div>` : `<div class="kpis">
        <div class="kpi"><span class="kpi__label">\u0412\u0435\u0440\u043E\u044F\u0442\u043D\u043E\u0441\u0442\u044C Up \u043F\u043E \u043C\u043E\u0434\u0435\u043B\u0438</span><span class="kpi__value">${pct(advice.modelProbability)}</span></div>
        <div class="kpi"><span class="kpi__label">\u0426\u0435\u043D\u0430 Up \u0441\u0435\u0439\u0447\u0430\u0441</span><span class="kpi__value">${fix(advice.marketPrice, 3)}</span></div>
        <div class="kpi"><span class="kpi__label">\u041F\u043E\u0440\u043E\u0433 \u0432\u0445\u043E\u0434\u0430 \u0432 Up</span><span class="kpi__value">${advice.thresholds.upEntry === null ? "\u2014" : fix(advice.thresholds.upEntry, 3)}</span></div>
        <div class="kpi"><span class="kpi__label">\u041F\u043E\u0440\u043E\u0433 \u0432\u0445\u043E\u0434\u0430 \u0432 Down</span><span class="kpi__value">${advice.thresholds.downEntry === null ? "\u2014" : fix(advice.thresholds.downEntry, 3)}</span></div>
      </div>`;
  const exits = advice.exits.length > 0 ? `<ol class="rules">${advice.exits.map(
    (rule) => `<li class="rule"><p class="rule__title">${escapeHTML(rule.title)}</p><p class="rule__text">${escapeHTML(rule.detail)}</p></li>`
  ).join("")}</ol>` : "";
  const cautions = advice.cautions.length > 0 ? `<ul class="cautions">${advice.cautions.map((text) => `<li>${escapeHTML(text)}</li>`).join("")}</ul>` : "";
  const trigger = advice.trigger ? `<p class="advice__trigger">${escapeHTML(advice.trigger)}</p>` : "";
  return `<section class="card card--pad" id="advice" aria-live="polite">
    <p class="section__title">\u0420\u0435\u043A\u043E\u043C\u0435\u043D\u0434\u0430\u0446\u0438\u044F</p>
    <div class="advice__head">
      <span class="badge${tone.badge ? ` ${tone.badge}` : ""}">${escapeHTML(advice.headline)}</span>
      <span class="advice__confidence">${escapeHTML(CONFIDENCE_LABELS[advice.confidence] ?? "")}</span>
    </div>
    <p class="advice__title">${escapeHTML(tone.title)}</p>
    <p class="advice__reason">${escapeHTML(advice.reason)}</p>
    ${trigger}
    ${kpis}
    ${adviceGauge(advice)}
    <p class="hint">\u0428\u043A\u0430\u043B\u0430 \u2014 \u0446\u0435\u043D\u0430 Up \u0432 \u0434\u043E\u043B\u044F\u0445 \u0432\u044B\u043F\u043B\u0430\u0442\u044B. \u0421\u043B\u0435\u0432\u0430 \u0437\u043E\u043D\u0430, \u0433\u0434\u0435 \u0440\u044B\u043D\u043E\u043A \u043E\u0446\u0435\u043D\u0438\u0432\u0430\u0435\u0442 \u0440\u043E\u0441\u0442 \u0434\u0435\u0448\u0435\u0432\u043B\u0435 \u043C\u043E\u0434\u0435\u043B\u0438; \u0441\u043F\u0440\u0430\u0432\u0430 \u2014 \u0433\u0434\u0435 \u0434\u0435\u0448\u0435\u0432\u043B\u0435 \u043E\u0446\u0435\u043D\u0435\u043D\u043E \u043F\u0430\u0434\u0435\u043D\u0438\u0435, \u0442\u043E \u0435\u0441\u0442\u044C \u0446\u0435\u043D\u0430 Up \u0437\u0430\u0432\u044B\u0448\u0435\u043D\u0430. \u041C\u0435\u0436\u0434\u0443 \u043D\u0438\u043C\u0438 \u0438\u0437\u0434\u0435\u0440\u0436\u043A\u0438 \u0441\u044A\u0435\u0434\u0430\u044E\u0442 \u043F\u0435\u0440\u0435\u0432\u0435\u0441 \u043D\u0430 \u043E\u0431\u0435\u0438\u0445 \u0441\u0442\u043E\u0440\u043E\u043D\u0430\u0445.</p>
    ${exits ? `<p class="advice__subtitle">\u041A\u043E\u0433\u0434\u0430 \u0432\u044B\u0445\u043E\u0434\u0438\u0442\u044C</p>${exits}` : ""}
    ${cautions}
    <p class="hint">\u0420\u0435\u0436\u0438\u043C \u0440\u0430\u0441\u0447\u0451\u0442\u0430: ${escapeHTML(advice.regimeLabel)}. \u0413\u043E\u0440\u0438\u0437\u043E\u043D\u0442 \u043A\u043E\u043D\u0442\u0440\u0430\u043A\u0442\u0430 \u2014 ${advice.barMinutes} \u043C\u0438\u043D. \u042D\u0442\u043E \u043F\u0440\u0430\u0432\u0438\u043B\u043E \u0432\u0445\u043E\u0434\u0430 \u043F\u043E \u0432\u0435\u0440\u043E\u044F\u0442\u043D\u043E\u0441\u0442\u044F\u043C \u0438 \u0446\u0435\u043D\u0435, \u0430 \u043D\u0435 \u043F\u0440\u0435\u0434\u0441\u043A\u0430\u0437\u0430\u043D\u0438\u0435 \u0434\u0432\u0438\u0436\u0435\u043D\u0438\u044F BTC: \u043C\u043E\u0434\u0435\u043B\u044C \u043D\u0435 \u0437\u043D\u0430\u0435\u0442 \u043D\u043E\u0432\u043E\u0441\u0442\u0435\u0439 \u0438 \u043B\u0438\u043A\u0432\u0438\u0434\u043D\u043E\u0441\u0442\u0438 \u043F\u043B\u043E\u0449\u0430\u0434\u043A\u0438.</p>
  </section>`;
}
function calculator(view, demoPrice) {
  return `<section class="card card--pad" id="calc">
    <form class="stack" method="post" action="entries" id="trade-form">
      <p class="section__title">\u041A\u0430\u043B\u044C\u043A\u0443\u043B\u044F\u0442\u043E\u0440 \u0441\u0434\u0435\u043B\u043A\u0438</p>
      <div class="fields-grid">
        <label class="field"><span class="field__label">\u0426\u0435\u043D\u0430 BTC, $</span><input name="spot" inputmode="decimal" value="${price(view.spot, 2)}" required /></label>
        <label class="field"><span class="field__label">\u0421\u0442\u0440\u0430\u0439\u043A Up, $</span><input name="strike" inputmode="decimal" value="${price(view.strike, 2)}" /></label>
        <label class="field"><span class="field__label">\u0426\u0435\u043D\u0430 Up, \u0434\u043E\u043B\u044F</span><input name="price" inputmode="decimal" value="${view.priceUp}" required /></label>
        <label class="field"><span class="field__label">\u0418\u0437\u0434\u0435\u0440\u0436\u043A\u0438, \u043F.\u043F.</span><input name="costs" inputmode="decimal" value="${view.costPoints}" /></label>
        <label class="field"><span class="field__label">\u0421\u0442\u0430\u0432\u043A\u0430, $</span><input name="stake" inputmode="decimal" value="${view.stake}" /></label>
      </div>
      <p class="actions">
        <button class="btn-primary" type="submit">\u0420\u0430\u0441\u0441\u0447\u0438\u0442\u0430\u0442\u044C \u0438 \u0441\u043E\u0445\u0440\u0430\u043D\u0438\u0442\u044C</button>
        <button type="button" id="recalc">\u0422\u043E\u043B\u044C\u043A\u043E \u0440\u0430\u0441\u0441\u0447\u0438\u0442\u0430\u0442\u044C</button>
        <button type="button" id="reset" data-demo="${demoPrice.toFixed(2)}">\u0421\u0431\u0440\u043E\u0441\u0438\u0442\u044C \u043A \u0446\u0435\u043D\u0435 \u0440\u044F\u0434\u0430</button>
      </p>
      <p class="status" id="status" role="status"></p>
    </form>
  </section>`;
}
function scanner(rows, spot) {
  const body = rows.map(
    (row) => `<tr>
        <td>${signedPercent(row.percent, 2)}</td>
        <td class="num col-optional">${price(row.strike)}</td>
        <td class="num">${pct(row.up)}</td>
        <td class="num">${pct(row.down)}</td>
        <td class="num col-optional">${pct(row.normalUp)}</td>
        <td class="num">${signedPoints(row.tailGap)}</td>
      </tr>`
  ).join("");
  return `<section class="card card--pad" id="scan">
    <p class="section__title">\u0421\u043A\u0430\u043D\u0435\u0440 \u0443\u0440\u043E\u0432\u043D\u0435\u0439</p>
    <p class="hint">\u0412\u0435\u0440\u043E\u044F\u0442\u043D\u043E\u0441\u0442\u044C Up \u0434\u043B\u044F \u0441\u0442\u0440\u0430\u0439\u043A\u0430 \u043D\u0430 \u0437\u0430\u0434\u0430\u043D\u043D\u043E\u043C \u0443\u0434\u0430\u043B\u0435\u043D\u0438\u0438 \u043E\u0442 \u0441\u043F\u043E\u0442\u0430 $${price(spot)}. \xAB\u041D\u043E\u0440\u043C\u0430\u043B\u044C\u043D\u0430\u044F\xBB \u043C\u043E\u0434\u0435\u043B\u044C \u2014 \u0442\u0430 \u0436\u0435 \u0434\u043E\u0445\u043E\u0434\u043D\u043E\u0441\u0442\u044C \u0441 \u0433\u0430\u0443\u0441\u0441\u043E\u0432\u044B\u043C \u0445\u0432\u043E\u0441\u0442\u043E\u043C; \u0440\u0430\u0437\u043D\u0438\u0446\u0430 \u043F\u043E\u043A\u0430\u0437\u044B\u0432\u0430\u0435\u0442, \u0441\u043A\u043E\u043B\u044C\u043A\u043E \u0440\u0435\u0434\u043A\u0438\u0445 \u0434\u0432\u0438\u0436\u0435\u043D\u0438\u0439 \u043D\u043E\u0440\u043C\u0430\u043B\u044C\u043D\u043E\u0435 \u0440\u0430\u0441\u043F\u0440\u0435\u0434\u0435\u043B\u0435\u043D\u0438\u0435 \u0442\u0435\u0440\u044F\u0435\u0442.</p>
    <div class="table-wrap">
      <table>
        <thead><tr><th>\u0423\u0434\u0430\u043B\u0435\u043D\u0438\u0435</th><th class="num col-optional">\u0421\u0442\u0440\u0430\u0439\u043A</th><th class="num">Up</th><th class="num">Down</th><th class="num col-optional">\u041D\u043E\u0440\u043C\u0430\u043B\u044C\u043D\u0430\u044F</th><th class="num"><span class="label-full">\u0425\u0432\u043E\u0441\u0442\u043E\u0432\u043E\u0439 \u043F\u0435\u0440\u0435\u0432\u0435\u0441</span><span class="label-short">\u0425\u0432\u043E\u0441\u0442</span></th></tr></thead>
        <tbody>${body}</tbody>
      </table>
    </div>
  </section>`;
}
function ledgerCard(ledger, stats) {
  const rows = ledger.map(
    (entry) => `<tr>
        <td data-label="\u041A\u043E\u0433\u0434\u0430">${new Date(entry.createdAt).toLocaleString("ru-RU", { dateStyle: "short", timeStyle: "short" })}</td>
        <td class="num" data-label="\u0421\u043F\u043E\u0442">${price(entry.spot)}</td>
        <td class="num" data-label="\u0421\u0442\u0440\u0430\u0439\u043A">${price(entry.strike)}</td>
        <td data-label="\u0421\u0442\u043E\u0440\u043E\u043D\u0430">${escapeHTML(entry.side === "up" ? "Up" : "Down")}</td>
        <td class="num" data-label="\u0412\u0435\u0440\u043E\u044F\u0442\u043D\u043E\u0441\u0442\u044C \u043C\u043E\u0434\u0435\u043B\u0438">${pct(entry.modelProbability)}</td>
        <td class="num" data-label="\u041F\u0435\u0440\u0435\u0432\u0435\u0441">${signedPct(entry.edge)}</td>
        <td class="num" data-label="\u041E\u0436\u0438\u0434\u0430\u043D\u0438\u0435">${entry.expectedProfit >= 0 ? "+" : "\u2212"}$${money(Math.abs(entry.expectedProfit))}</td>
        <td class="num" data-label=""><form method="post" action="entries/${entry.id}/delete"><button class="btn-danger" type="submit">\u0423\u0434\u0430\u043B\u0438\u0442\u044C</button></form></td>
      </tr>`
  ).join("");
  const body = ledger.length ? `<div class="table-wrap table-wrap--cards"><table>
        <thead><tr><th>\u041A\u043E\u0433\u0434\u0430</th><th class="num">\u0421\u043F\u043E\u0442</th><th class="num">\u0421\u0442\u0440\u0430\u0439\u043A</th><th>\u0421\u0442\u043E\u0440\u043E\u043D\u0430</th><th class="num">p \u043C\u043E\u0434\u0435\u043B\u0438</th><th class="num">\u041F\u0435\u0440\u0435\u0432\u0435\u0441</th><th class="num">\u041E\u0436\u0438\u0434\u0430\u043D\u0438\u0435</th><th></th></tr></thead>
        <tbody>${rows}</tbody>
      </table></div>` : '<p class="empty">\u0416\u0443\u0440\u043D\u0430\u043B \u043F\u0443\u0441\u0442: \u0440\u0430\u0441\u0441\u0447\u0438\u0442\u0430\u0439\u0442\u0435 \u0441\u0434\u0435\u043B\u043A\u0443 \u0438 \u0441\u043E\u0445\u0440\u0430\u043D\u0438\u0442\u0435 \u0435\u0451.</p>';
  return `<section class="card card--pad" id="log">
    <p class="section__title">\u0416\u0443\u0440\u043D\u0430\u043B \u0440\u0430\u0441\u0447\u0451\u0442\u043E\u0432</p>
    <div class="kpis">
      <div class="kpi"><span class="kpi__label">\u0412\u0441\u0435\u0433\u043E</span><span class="kpi__value">${stats.count}</span></div>
      <div class="kpi"><span class="kpi__label">\u0421 \u043F\u0435\u0440\u0435\u0432\u0435\u0441\u043E\u043C</span><span class="kpi__value">${stats.positive}</span></div>
      <div class="kpi"><span class="kpi__label">\u0421\u0440\u0435\u0434\u043D\u0438\u0439 \u043F\u0435\u0440\u0435\u0432\u0435\u0441</span><span class="kpi__value">${signedPct(stats.averageEdge)}</span></div>
    </div>
    ${body}
  </section>`;
}
function screen(context, data) {
  const notice = data.notice ? `<p class="status status--ok" role="status">${escapeHTML(data.notice)}</p>` : "";
  return appPage({
    title: appTitle(context.req.raw, APP_TITLE),
    request: context.req.raw,
    style: APP_STYLE,
    lang: "ru",
    nav: navigation(),
    head: '<link rel="stylesheet" href="app.css" /><script src="screen.js" defer></script>',
    body: `
      ${notice}
      ${dataCard(data.data, data.refresh)}
      ${disclaimer()}
      ${chartCard(data.view, data.chart)}
      ${calculator(data.view, data.data.model.lastPrice)}
      ${resultCard(data.view)}
      ${adviceCard(data.advice)}
      ${scanner(data.rows, data.view.spot || data.data.model.lastPrice)}
      ${ledgerCard(data.ledger, data.stats)}
      ${modelSummary(data.data.model)}
    `
  });
}

// src/routes.ts
var MAX_TEXT = 240;
function screenPath(query) {
  const base = appBasePath();
  return `${base === "/" ? "" : base}/?${query}`;
}
function numberFrom(value, fallback) {
  if (value === void 0 || value.trim() === "") return fallback;
  const parsed = Number(value.trim().replace(/\s+/g, "").replace(",", "."));
  return Number.isFinite(parsed) ? parsed : fallback;
}
function viewFromQuery(query, data) {
  const spotText = query.spot ?? String(data.model.lastPrice);
  const strikeText = query.strike ?? "";
  const priceText = query.price ?? "0.50";
  const costsText = query.costs ?? "0.5";
  const stakeText = query.stake ?? "1000";
  const parsed = parseTrade({
    spot: spotText,
    strike: strikeText,
    price: priceText,
    costs: costsText,
    stake: stakeText
  });
  const spot = numberFrom(spotText, data.model.lastPrice);
  if (!parsed.ok) {
    return {
      spot,
      strike: numberFrom(strikeText, spot),
      priceUp: numberFrom(priceText, 0.5),
      costPoints: numberFrom(costsText, 0.5),
      stake: numberFrom(stakeText, 0),
      result: null,
      error: parsed.error
    };
  }
  return {
    spot: parsed.input.spot,
    strike: parsed.input.strike,
    priceUp: parsed.input.priceUp,
    costPoints: parsed.input.costPoints,
    stake: parsed.input.stake,
    result: evaluateTrade(data.model, parsed.input),
    error: null
  };
}
function adviceFor(data, view) {
  if (!view.result) return null;
  return advise(data.model, view.result.input, {
    lastAt: data.dataset.lastAt,
    now: Date.now(),
    intervalMinutes: data.dataset.intervalMinutes
  });
}
function noticeOf(query) {
  if (typeof query.notice !== "string") return null;
  return query.notice.slice(0, MAX_TEXT);
}
async function readUpload(body) {
  const file = body.file;
  if (!(file instanceof File)) {
    return { ok: false, error: "\u041F\u0440\u0438\u043A\u0440\u0435\u043F\u0438\u0442\u0435 CSV-\u0444\u0430\u0439\u043B \u0441 \u0438\u0441\u0442\u043E\u0440\u0438\u0435\u0439 \u0446\u0435\u043D." };
  }
  if (file.size > MAX_UPLOAD_BYTES) {
    return { ok: false, error: "\u0424\u0430\u0439\u043B \u0431\u043E\u043B\u044C\u0448\u0435 8 \u041C\u0411 \u2014 \u0441\u043E\u043A\u0440\u0430\u0442\u0438\u0442\u0435 \u0438\u0441\u0442\u043E\u0440\u0438\u044E." };
  }
  const text = await file.text();
  const name = (file.name || "history.csv").slice(0, 120);
  return { ok: true, text, name };
}
function createRoutes() {
  const ui = new Hono3();
  ui.get(`/${APP_STYLESHEET_PATH}`, (context) => appStylesheetResponse(context.req.raw));
  ui.get("/screen.js", serveStatic({ root: "./static", path: "screen.js" }));
  ui.get("/app.css", serveStatic({ root: "./static", path: "app.css" }));
  ui.get("/", async (context) => {
    const query = context.req.query();
    const manual = query.refresh === "0";
    const refresh = manual ? null : await refreshOnOpen().catch(() => null);
    const data = activeData();
    const view = viewFromQuery(query, data);
    const notice = noticeOf(query);
    const timeframe = timeframeById(query.tf ?? DEFAULT_TIMEFRAME);
    const depth = parseDepth(query.depth ?? String(DEFAULT_DEPTH));
    const base = candlesOf(data.dataset);
    return context.html(
      screen(context, {
        view,
        ledger: entries(),
        stats: entryStats(),
        rows: ladder(data.model, view.spot || data.model.lastPrice),
        data,
        notice,
        refresh,
        advice: adviceFor(data, view),
        chart: {
          candles: chartWindow(base, timeframe.minutes, depth),
          timeframe: timeframe.id,
          depth,
          realOhlc: datasetOhlc(data.dataset),
          totalBars: base.length,
          timeKnown: datasetHasTime(data.dataset)
        }
      })
    );
  });
  ui.post("/refresh", async (context) => {
    resetRefreshState();
    const result = await refreshOnOpen({ budgetMs: 8e3 });
    return context.redirect(screenPath(`notice=${encodeURIComponent(result.message)}`), 303);
  });
  ui.get("/api/refresh", (context) => {
    const data = activeData();
    const state2 = refreshState();
    return context.json({
      ok: true,
      venue: OKX.id,
      venueLabel: OKX.label,
      source: {
        kind: data.dataset.kind,
        venue: data.dataset.venue,
        label: data.dataset.label,
        bars: data.model.bars,
        lastAt: data.dataset.lastAt,
        firstAt: data.dataset.firstAt,
        ageMinutes: data.dataset.lastAt === null ? null : Math.round((Date.now() - data.dataset.lastAt) / 6e4)
      },
      refresh: state2,
      // Куда приложение ходит и что видит про сеть: без этого сбой
      // «биржа недоступна» не отличить от неверного адреса или закрытого egress.
      diagnostics: diagnoseSource()
    });
  });
  ui.post("/api/evaluate", async (context) => {
    let payload;
    try {
      payload = await context.req.json();
    } catch {
      return context.json({ ok: false, error: "\u041E\u0436\u0438\u0434\u0430\u043B\u0441\u044F JSON." }, 400);
    }
    const parsed = parseTrade(payload ?? {});
    if (!parsed.ok) return context.json({ ok: false, error: parsed.error }, 422);
    const data = activeData();
    return context.json({ ok: true, result: evaluateTrade(data.model, parsed.input) });
  });
  ui.get("/api/advice", (context) => {
    const query = context.req.query();
    const data = activeData();
    const view = viewFromQuery(query, data);
    if (!view.result) {
      return context.json({ ok: false, error: view.error ?? "\u041D\u0435\u0442 \u0440\u0430\u0441\u0447\u0451\u0442\u0430" }, 422);
    }
    const advice = adviceFor(data, view);
    return context.json({ ok: true, advice, source: { lastAt: data.dataset.lastAt, kind: data.dataset.kind } });
  });
  ui.get("/api/ladder", (context) => {
    const raw2 = context.req.query("spot");
    const data = activeData();
    const spot = raw2 ? Number(raw2.replace(",", ".")) : data.model.lastPrice;
    if (!Number.isFinite(spot) || spot <= 0) {
      return context.json({ ok: false, error: "\u0426\u0435\u043D\u0430 BTC \u0434\u043E\u043B\u0436\u043D\u0430 \u0431\u044B\u0442\u044C \u0431\u043E\u043B\u044C\u0448\u0435 \u043D\u0443\u043B\u044F." }, 422);
    }
    return context.json({ ok: true, spot, rows: ladder(data.model, spot) });
  });
  ui.get("/api/data", (context) => {
    const data = activeData();
    return context.json({
      ok: true,
      source: {
        kind: data.dataset.kind,
        venue: data.dataset.venue,
        label: data.dataset.label,
        origin: data.dataset.source,
        symbol: data.dataset.symbol,
        intervalMinutes: data.dataset.intervalMinutes,
        bars: data.model.bars,
        firstAt: data.dataset.firstAt,
        lastAt: data.dataset.lastAt,
        gaps: data.dataset.gaps,
        uploadedAt: data.dataset.uploadedAt
      },
      stats: {
        firstPrice: data.model.firstPrice,
        lastPrice: data.model.lastPrice,
        minPrice: data.model.minPrice,
        maxPrice: data.model.maxPrice,
        dailyVol: data.model.dailyVol,
        kurtosis: data.model.kurtosis,
        regime: data.model.currentRegime,
        regimeLabel: data.model.regimes[data.model.currentRegime]?.label ?? "",
        builtAt: data.builtAt
      }
    });
  });
  ui.post("/api/data", async (context) => {
    const contentType2 = context.req.header("content-type") ?? "";
    if (!contentType2.includes("multipart/form-data")) {
      return context.json({ ok: false, error: "\u041E\u0436\u0438\u0434\u0430\u043B\u0430\u0441\u044C \u0444\u043E\u0440\u043C\u0430 \u0441 \u0444\u0430\u0439\u043B\u043E\u043C CSV." }, 415);
    }
    let body;
    try {
      body = await context.req.parseBody();
    } catch {
      return context.json({ ok: false, error: "\u041D\u0435 \u0443\u0434\u0430\u043B\u043E\u0441\u044C \u043F\u0440\u043E\u0447\u0438\u0442\u0430\u0442\u044C \u0444\u043E\u0440\u043C\u0443." }, 400);
    }
    const upload = await readUpload(body);
    if (!upload.ok) return context.json({ ok: false, error: upload.error }, 422);
    const result = uploadDataset(upload.text, upload.name);
    if (!result.ok) return context.json({ ok: false, error: result.error }, 422);
    return context.json({
      ok: true,
      source: {
        kind: result.data.dataset.kind,
        label: result.data.dataset.label,
        bars: result.data.model.bars
      }
    });
  });
  ui.post("/data", async (context) => {
    let body;
    try {
      body = await context.req.parseBody();
    } catch {
      return context.redirect(screenPath("notice=\u041D\u0435 \u0443\u0434\u0430\u043B\u043E\u0441\u044C \u043F\u0440\u043E\u0447\u0438\u0442\u0430\u0442\u044C \u0444\u043E\u0440\u043C\u0443."), 303);
    }
    const action = typeof body.action === "string" ? body.action : "upload";
    if (action === "reset") {
      resetDataset();
      return context.redirect(screenPath("notice=\u0412\u043E\u0437\u0432\u0440\u0430\u0449\u0435\u043D\u0430 \u0432\u0441\u0442\u0440\u043E\u0435\u043D\u043D\u0430\u044F \u0438\u0441\u0442\u043E\u0440\u0438\u044F Binance."), 303);
    }
    const upload = await readUpload(body);
    if (!upload.ok) {
      return context.redirect(screenPath(`notice=${encodeURIComponent(upload.error)}`), 303);
    }
    const result = uploadDataset(upload.text, upload.name);
    if (!result.ok) {
      return context.redirect(screenPath(`notice=${encodeURIComponent(result.error)}`), 303);
    }
    const message = `\u0417\u0430\u0433\u0440\u0443\u0436\u0435\u043D\u043E: ${result.data.model.bars} \u043D\u0430\u0431\u043B\u044E\u0434\u0435\u043D\u0438\u0439, \u0440\u044F\u0434 \u043F\u0435\u0440\u0435\u0441\u043E\u0431\u0440\u0430\u043D.`;
    return context.redirect(screenPath(`notice=${encodeURIComponent(message)}`), 303);
  });
  ui.post("/api/entries", async (context) => {
    let payload;
    try {
      payload = await context.req.json();
    } catch {
      return context.json({ ok: false, error: "\u041E\u0436\u0438\u0434\u0430\u043B\u0441\u044F JSON." }, 400);
    }
    const parsed = parseTrade(payload ?? {});
    if (!parsed.ok) return context.json({ ok: false, error: parsed.error }, 422);
    const data = activeData();
    const result = evaluateTrade(data.model, parsed.input);
    const entry = createEntry({
      spot: parsed.input.spot,
      strike: parsed.input.strike,
      priceUp: parsed.input.priceUp,
      costPoints: parsed.input.costPoints,
      stake: parsed.input.stake,
      side: result.best.side,
      modelProbability: Math.round(result.best.modelProbability * 1e4) / 1e4,
      edge: Math.round(result.best.edge * 1e4) / 1e4,
      expectedProfit: Math.round(result.expectedProfit * 100) / 100,
      regime: result.probabilities.regimeLabel
    });
    return context.json({ ok: true, entry }, 201);
  });
  ui.get("/api/entries", (context) => context.json({ ok: true, entries: entries() }));
  ui.post("/api/entries/:id/delete", (context) => {
    const id = Number(context.req.param("id"));
    if (!Number.isInteger(id) || id <= 0) {
      return context.json({ ok: false, error: "\u041D\u0435\u0432\u0435\u0440\u043D\u044B\u0439 \u043D\u043E\u043C\u0435\u0440 \u0437\u0430\u043F\u0438\u0441\u0438." }, 422);
    }
    if (!removeEntry(id)) return context.json({ ok: false, error: "\u0417\u0430\u043F\u0438\u0441\u044C \u043D\u0435 \u043D\u0430\u0439\u0434\u0435\u043D\u0430." }, 404);
    return context.json({ ok: true });
  });
  ui.post("/entries", async (context) => {
    const form = await context.req.parseBody();
    const parsed = parseTrade(form);
    if (!parsed.ok) return context.redirect(screenPath(`notice=${encodeURIComponent(parsed.error)}`), 303);
    const data = activeData();
    const result = evaluateTrade(data.model, parsed.input);
    createEntry({
      spot: parsed.input.spot,
      strike: parsed.input.strike,
      priceUp: parsed.input.priceUp,
      costPoints: parsed.input.costPoints,
      stake: parsed.input.stake,
      side: result.best.side,
      modelProbability: Math.round(result.best.modelProbability * 1e4) / 1e4,
      edge: Math.round(result.best.edge * 1e4) / 1e4,
      expectedProfit: Math.round(result.expectedProfit * 100) / 100,
      regime: result.probabilities.regimeLabel
    });
    const query = new URLSearchParams({
      spot: String(parsed.input.spot),
      strike: String(parsed.input.strike),
      price: String(parsed.input.priceUp),
      costs: String(parsed.input.costPoints),
      stake: String(parsed.input.stake),
      notice: "\u0420\u0430\u0441\u0447\u0451\u0442 \u0441\u043E\u0445\u0440\u0430\u043D\u0451\u043D \u0432 \u0436\u0443\u0440\u043D\u0430\u043B."
    });
    return context.redirect(screenPath(query.toString()), 303);
  });
  ui.post("/entries/:id/delete", (context) => {
    const id = Number(context.req.param("id"));
    if (Number.isInteger(id) && id > 0) removeEntry(id);
    return context.redirect(screenPath("notice=\u0417\u0430\u043F\u0438\u0441\u044C \u0443\u0434\u0430\u043B\u0435\u043D\u0430."), 303);
  });
  return ui;
}

// src/server.ts
var app = new Hono3({ strict: false });
app.use("*", async (context, next) => {
  await next();
  context.header("Content-Security-Policy", APP_CSP);
  context.header("X-Content-Type-Options", "nosniff");
});
app.get("/healthz", (context) => context.json({ ok: true }));
app.route(appBasePath(), createRoutes());
serve({ fetch: app.fetch, port: 8080 });
