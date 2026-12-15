import { omitUndefined } from "../shared.js";
import { NAMESPACE, readToolJsonText } from "./toolJson.js";

type ProviderOptions = Record<string, Record<string, unknown>>;

/**
 * What the AI SDK shows on a tool's UI part but leaves out of the model
 * messages that are saved: the tool's title and metadata, and whether the part
 * is a `dynamic-tool`. A saved call keeps all three and its result keeps
 * `dynamic`, so a result on another page reloads as the same part.
 */
export type ToolDetails = {
  title?: string;
  toolMetadata?: Record<string, unknown>;
  dynamic?: boolean;
};

export function callDetails(part: object): ToolDetails {
  const { title, toolMetadata, dynamic } = part as ToolDetails;
  return {
    ...(title != null ? { title } : {}),
    ...(toolMetadata != null ? { toolMetadata } : {}),
    ...(dynamic ? { dynamic } : {}),
  };
}

export function resultDetails(details: ToolDetails): ToolDetails {
  return details.dynamic ? { dynamic: true } : {};
}

/** The details of a tool's UI part. */
export function toolPartDetails(part: { type: string }): ToolDetails {
  return callDetails({ ...part, dynamic: part.type === "dynamic-tool" });
}

/**
 * A saved part keeps its title and metadata in their own fields, and `dynamic`
 * in its providerOptions, which every version's schema accepts.
 */
export function withToolDetails<P extends object>(
  part: P,
  { title, toolMetadata, dynamic }: ToolDetails,
): P {
  const options = (part as { providerOptions?: ProviderOptions })
    .providerOptions;
  return {
    ...part,
    ...(title != null ? { title } : {}),
    ...(toolMetadata != null ? { toolMetadata } : {}),
    ...(dynamic
      ? {
          providerOptions: {
            ...options,
            [NAMESPACE]: { ...options?.[NAMESPACE], dynamic: true },
          },
        }
      : {}),
  };
}

/** The details a saved call or result keeps. */
export function savedToolDetails(part: object): ToolDetails {
  const { title, toolMetadata, providerOptions } = part as ToolDetails & {
    providerOptions?: ProviderOptions;
  };
  const stored = providerOptions?.[NAMESPACE];
  return {
    ...(title != null ? { title } : {}),
    ...(toolMetadata != null
      ? { toolMetadata }
      : typeof stored?.toolMetadata === "string"
        ? omitUndefined({
            toolMetadata: readToolJsonText(
              stored.toolMetadata,
              stored.toolMetadataEncoding === "convex" ? "convex" : true,
            ) as ToolDetails["toolMetadata"],
          })
        : {}),
    ...(stored?.dynamic === true ? { dynamic: true } : {}),
  };
}

/** A saved part's providerOptions as the model gets them. */
export function withoutToolDetails<O extends ProviderOptions>(
  providerOptions: O | undefined,
): O | undefined {
  const stored = providerOptions?.[NAMESPACE];
  if (!stored || !("toolMetadata" in stored || "dynamic" in stored)) {
    return providerOptions;
  }
  const {
    toolMetadata: _,
    toolMetadataEncoding: __,
    dynamic: ___,
    ...rest
  } = stored;
  const { [NAMESPACE]: ____, ...others } = providerOptions!;
  const kept = Object.keys(rest).length
    ? { ...others, [NAMESPACE]: rest }
    : others;
  return Object.keys(kept).length ? (kept as O) : undefined;
}

/** The type and details of the UI part for a saved call or result. */
export function toolPartFields(toolName: string, part: object) {
  const { title, toolMetadata, dynamic } = savedToolDetails(part);
  return {
    ...(dynamic
      ? { type: "dynamic-tool" as const, toolName }
      : { type: `tool-${toolName}` as const }),
    ...(title != null ? { title } : {}),
    ...(toolMetadata != null ? { toolMetadata } : {}),
  };
}
