type SectionToggleButtonProps = {
  isOpen: boolean;
  onClick: () => void;
};

function SectionToggleButton({
  isOpen,
  onClick,
}: SectionToggleButtonProps) {
  return (
    <button
      type="button"
      onClick={onClick}
      className="inline-flex items-center justify-center rounded-xl border border-slate-300 px-3 py-2 text-sm font-medium text-slate-700 transition hover:bg-slate-100"
    >
      {isOpen ? "Collapse" : "Expand"}
    </button>
  );
}

export default SectionToggleButton;