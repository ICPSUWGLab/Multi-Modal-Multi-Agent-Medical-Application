import { NavLink } from "react-router-dom";

function Navbar() {
  const baseLinkClasses =
    "rounded-xl px-4 py-2 text-sm font-medium transition";
  const activeClasses = "bg-slate-900 text-white";
  const inactiveClasses = "text-slate-700 hover:bg-slate-100";

  return (
    <nav className="mb-8 rounded-2xl bg-white p-3 shadow-sm ring-1 ring-slate-200">
      <div className="flex flex-wrap items-center gap-2">
        <NavLink
          to="/"
          className={({ isActive }) =>
            `${baseLinkClasses} ${isActive ? activeClasses : inactiveClasses}`
          }
        >
          Home
        </NavLink>

        <NavLink
          to="/history"
          className={({ isActive }) =>
            `${baseLinkClasses} ${isActive ? activeClasses : inactiveClasses}`
          }
        >
          History
        </NavLink>
      </div>
    </nav>
  );
}

export default Navbar;