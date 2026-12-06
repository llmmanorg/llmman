import type { LoginMethod } from "@/api/logins";

export const method = (
  name: string,
  kind: LoginMethod["kind"],
  over: Partial<LoginMethod> = {},
): LoginMethod => ({
  name,
  kind,
  summary: `summary of ${name}`,
  default: false,
  advanced: false,
  inputs: [],
  ...over,
});
