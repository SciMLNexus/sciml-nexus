export interface DomainMeta {
  key: string;
  label: string;
  color: string;
}

export const DOMAIN_META: Record<string, DomainMeta> = {
  fluid_dynamics: { key: "fluid_dynamics", label: "Fluids", color: "#9ADCFF" },
  heat_transfer: { key: "heat_transfer", label: "Heat", color: "#FFB39A" },
  solid_mechanics: { key: "solid_mechanics", label: "Solids", color: "#B7D9A8" },
  electromagnetics: { key: "electromagnetics", label: "EM & Optics", color: "#CDB8FF" },
  chemical_bio: { key: "chemical_bio", label: "Chemistry & Bio", color: "#9AE6D0" },
  energy_systems: { key: "energy_systems", label: "Energy", color: "#FFE08A" },
  aerospace_geo: { key: "aerospace_geo", label: "Aerospace & Geo", color: "#A9B8FF" },
  quant_finance: { key: "quant_finance", label: "Quant Finance", color: "#FFB8D2" }
};

export function getDomainColor(domain: string): string {
  return DOMAIN_META[domain]?.color ?? "#CDB8FF";
}

export function getDomainLabel(domain: string): string {
  return DOMAIN_META[domain]?.label ?? domain;
}
