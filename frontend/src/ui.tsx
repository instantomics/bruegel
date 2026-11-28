import type { ButtonHTMLAttributes, HTMLAttributes, ReactNode } from "react";

export function Button({
  active,
  className = "",
  tone = "default",
  type = "button",
  ...props
}: ButtonHTMLAttributes<HTMLButtonElement> & {
  active?: boolean;
  tone?: "default" | "primary" | "danger";
}) {
  const pressed = props["aria-pressed"] ?? (active === undefined ? undefined : active);
  const classes = [
    "pt-button",
    tone !== "default" && `pt-button-${tone}`,
    active && "pt-button-active",
    className
  ].filter(Boolean).join(" ");
  return <button type={type} className={classes} {...props} aria-pressed={pressed} />;
}

/** A panel's title; with ``collapse``, a button folds the panel to this header. */
export function PanelHeader({ title, meta, collapse }: {
  title: string;
  meta?: ReactNode;
  collapse?: { collapsed: boolean; onToggle: () => void };
}) {
  return (
    <header className="pt-panel-header">
      <h2 className="pt-panel-title">{title}</h2>
      {!collapse?.collapsed && meta}
      {collapse && (
        <button
          type="button"
          className="panel-collapse"
          aria-expanded={!collapse.collapsed}
          aria-label={collapse.collapsed ? `Show ${title}` : `Fold ${title}`}
          title={collapse.collapsed ? `Show ${title}` : `Fold ${title}`}
          onClick={collapse.onToggle}
        ><i className={`bi bi-chevron-${collapse.collapsed ? "down" : "up"}`} aria-hidden="true" /></button>
      )}
    </header>
  );
}

export function Badge({
  children,
  tone = "default"
}: {
  children: ReactNode;
  tone?: "default" | "success" | "warning" | "danger";
}) {
  return (
    <span className={`pt-badge ${tone !== "default" ? `pt-badge-${tone}` : ""}`}>
      {children}
    </span>
  );
}

export function Notice({
  children,
  tone = "default",
  className = "",
  ...props
}: HTMLAttributes<HTMLDivElement> & {
  tone?: "default" | "warning" | "danger";
}) {
  return (
    <div
      className={`pt-notice ${tone !== "default" ? `pt-notice-${tone}` : ""} ${className}`}
      {...props}
    >
      {children}
    </div>
  );
}

export function Loading({ label, fullPage = false }: { label: string; fullPage?: boolean }) {
  return (
    <div className={`loading ${fullPage ? "full-page" : ""}`} role="status">
      <span className="loading-rule" />
      <strong>{label}</strong>
    </div>
  );
}
