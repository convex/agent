// Fails when a type this package exports stops fitting one of the package's
// own input types once an app turns `exactOptionalPropertyTypes` on.
//
// The 0.7.12 bug this guards against (#681): `extractText` took a hand-written
// `MessageLike` whose parts had `providerExecuted?: boolean`, while the
// published type of the stored `Message` had
// `providerExecuted?: boolean | undefined`. With the option off those are the
// same type, so the repo's own typecheck and tests passed. With it on,
// `extractText(doc.message)` did not compile.
//
// The mismatch came from building `dist/*.d.ts` with the option off: tsc then
// writes types inferred from `v.optional` with `| undefined` and copies the
// hand-written ones as they are. tsconfig.json now builds with the option on,
// which writes both the same way. This script stays as the check on the built
// files themselves: it loads them twice, with the option off and on, and asks
// the type checker whether each exported type is assignable to each input
// type. A pair that is assignable only with the option off is the bug, and it
// would come back if the build option were turned off.
//
// run.sh runs this after `npm run build`.
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import ts from "typescript";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const dist = path.join(root, "dist") + path.sep;
const packageJson = JSON.parse(
  fs.readFileSync(path.join(root, "package.json"), "utf8"),
);
// Every `types` file in package.json `exports`: what an app can import.
const entries = Object.values(packageJson.exports)
  .map((entry) => entry.types)
  .filter((types) => types !== undefined)
  .map((types) => path.join(root, types));

const neverUseful =
  ts.TypeFlags.Any |
  ts.TypeFlags.Unknown |
  ts.TypeFlags.Never |
  ts.TypeFlags.TypeParameter;

/**
 * Returns the "source -> target" pairs that are assignable when the built
 * declaration files are loaded with `exactOptionalPropertyTypes` set to
 * `exact`.
 */
function assignablePairs(exact) {
  const program = ts.createProgram(entries, {
    strict: true,
    exactOptionalPropertyTypes: exact,
    module: ts.ModuleKind.ESNext,
    moduleResolution: ts.ModuleResolutionKind.Bundler,
    skipLibCheck: true,
    noEmit: true,
    types: [],
  });
  const checker = program.getTypeChecker();

  const isArray = (type) =>
    checker.isArrayType(type) || checker.isTupleType(type);
  const isPlainObject = (type) =>
    (type.flags & ts.TypeFlags.Object) !== 0 &&
    !isArray(type) &&
    type.getCallSignatures().length === 0;
  const declaredInDist = (type) => {
    const declaration = (type.aliasSymbol ?? type.symbol)?.declarations?.[0];
    return (
      declaration === undefined ||
      declaration.getSourceFile().fileName.startsWith(dist)
    );
  };

  // Sources: each non-generic type an entry exports, and the object types
  // inside it two property levels down. `MessageDoc` gives `MessageDoc`,
  // `MessageDoc.message` and each content part, because apps pass those pieces
  // to helpers too.
  const sources = new Map();
  function addSource(name, type, depth, seen) {
    type = checker.getNonNullableType(type);
    if (seen.has(type) || type.flags & neverUseful) return;
    seen.add(type);
    if (isArray(type)) {
      for (const element of checker.getTypeArguments(type)) {
        addSource(name + "[]", element, depth, seen);
      }
      return;
    }
    if (type.isUnion()) {
      if (!sources.has(name)) sources.set(name, type);
      type.types.forEach((member, i) =>
        addSource(`${name}|${i}`, member, depth, seen),
      );
      return;
    }
    if (!isPlainObject(type)) return;
    if (!sources.has(name)) sources.set(name, type);
    if (depth === 0) return;
    for (const property of type.getProperties()) {
      const declaration = property.declarations?.[0];
      if (!declaration?.getSourceFile().fileName.startsWith(dist)) continue;
      addSource(
        `${name}.${property.name}`,
        checker.getTypeOfSymbol(property),
        depth - 1,
        seen,
      );
    }
  }

  // Targets: the parameter types of each function an entry exports, and each
  // non-generic type declared in the declaration files, exported or not.
  // The second group is where hand-written stand-ins such as `MessageDocLike`
  // sit when a generic or conditional type hides them from the parameter list,
  // as in `useThreadMessages`.
  const targets = new Map();
  function addTarget(name, type) {
    type = checker.getNonNullableType(type);
    while (checker.isArrayType(type)) {
      type = checker.getTypeArguments(type)[0];
      name += "[]";
    }
    if (type.flags & neverUseful) return;
    if (!type.isUnion() && !isPlainObject(type)) return;
    // A type from another package, such as the AI SDK's `FilePart`, is not
    // ours to loosen.
    const objects = type.isUnion() ? type.types.filter(isPlainObject) : [type];
    if (!declaredInDist(type) || !objects.some(declaredInDist)) return;
    // A type with no required property accepts nearly every object, so a pair
    // with it says nothing about whether the two were meant to match.
    const properties = type.isUnion() ? [] : type.getProperties();
    if (
      !type.isUnion() &&
      properties.every((property) => property.flags & ts.SymbolFlags.Optional)
    ) {
      return;
    }
    targets.set(name, type);
  }

  for (const entry of entries) {
    const moduleSymbol = checker.getSymbolAtLocation(
      program.getSourceFile(entry),
    );
    for (const exported of checker.getExportsOfModule(moduleSymbol)) {
      const symbol =
        exported.flags & ts.SymbolFlags.Alias
          ? checker.getAliasedSymbol(exported)
          : exported;
      const isType =
        symbol.flags & (ts.SymbolFlags.TypeAlias | ts.SymbolFlags.Interface);
      if (isType && !symbol.declarations?.[0]?.typeParameters) {
        addSource(
          exported.name,
          checker.getDeclaredTypeOfSymbol(symbol),
          2,
          new Set(),
        );
      }
      if (!symbol.valueDeclaration) continue;
      const valueType = checker.getTypeOfSymbolAtLocation(
        symbol,
        symbol.valueDeclaration,
      );
      for (const signature of valueType.getCallSignatures()) {
        for (const parameter of signature.getParameters()) {
          addTarget(
            `${exported.name}(${parameter.name})`,
            checker.getTypeOfSymbol(parameter),
          );
        }
        for (const typeParameter of signature.getTypeParameters() ?? []) {
          const constraint = typeParameter.getConstraint();
          if (constraint) {
            addTarget(
              `${exported.name}<${typeParameter.symbol.name}>`,
              constraint,
            );
          }
        }
      }
    }
  }
  for (const file of program.getSourceFiles()) {
    if (!file.fileName.startsWith(dist)) continue;
    const relative = path.relative(dist, file.fileName);
    for (const statement of file.statements) {
      const isNamedType =
        ts.isTypeAliasDeclaration(statement) ||
        ts.isInterfaceDeclaration(statement);
      if (!isNamedType || statement.typeParameters) continue;
      const symbol = checker.getSymbolAtLocation(statement.name);
      addTarget(
        `${statement.name.text} in dist/${relative}`,
        checker.getDeclaredTypeOfSymbol(symbol),
      );
    }
  }

  const pairs = new Map();
  for (const [sourceName, source] of sources) {
    for (const [targetName, target] of targets) {
      if (checker.isTypeAssignableTo(source, target)) {
        pairs.set(`${sourceName} -> ${targetName}`, [sourceName, targetName]);
      }
    }
  }
  return { pairs, sources: sources.size, targets: targets.size };
}

const loose = assignablePairs(false);
const exact = assignablePairs(true);
if (loose.sources === 0 || loose.targets === 0 || loose.pairs.size === 0) {
  // An empty comparison would pass without checking anything.
  console.error(
    `exact-optional-inputs: found ${loose.sources} exported types, ` +
      `${loose.targets} input types and ${loose.pairs.size} matching pairs ` +
      "in dist. Run `npm run build` first.",
  );
  process.exit(1);
}

// Group the broken pairs by target, since one missing `| undefined` on a
// target breaks every source that used to fit it.
const brokenByTarget = new Map();
for (const [key, [sourceName, targetName]] of loose.pairs) {
  if (exact.pairs.has(key)) continue;
  const brokenSources = brokenByTarget.get(targetName) ?? [];
  brokenSources.push(sourceName);
  brokenByTarget.set(targetName, brokenSources);
}

if (brokenByTarget.size > 0) {
  console.error(
    "These input types accept one of the package's exported types only when " +
      "the app has `exactOptionalPropertyTypes` off:\n",
  );
  for (const [targetName, brokenSources] of [...brokenByTarget].sort()) {
    brokenSources.sort((a, b) => a.length - b.length);
    const others =
      brokenSources.length > 1 ? ` and ${brokenSources.length - 1} more` : "";
    console.error(`  ${targetName}\n    rejects ${brokenSources[0]}${others}`);
  }
  console.error(
    "\nIn the source of each input type listed, write its optional " +
      "properties as `name?: T | undefined`, or build the type from the " +
      "validator's type instead of copying its shape. Types inferred from " +
      "`v.optional` always include `| undefined`.",
  );
  process.exit(1);
}
console.log(
  `exact-optional-inputs: ${loose.pairs.size} pairs of exported type and ` +
    "input type match the same with exactOptionalPropertyTypes on and off",
);
