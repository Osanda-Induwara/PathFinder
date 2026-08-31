import { useEffect, useState } from "react";
import axios from "axios";

const API_URL = import.meta.env.VITE_API_URL || "http://localhost:8000";
const api = axios.create({ baseURL: API_URL });

function formatNumber(value) {
  return new Intl.NumberFormat("en", { notation: "compact", maximumFractionDigits: 1 }).format(value || 0);
}

function CourseCard({ course, onSelect, selected }) {
  return (
    <button className={`course-card text-left ${selected ? "course-card-selected" : ""}`} onClick={() => onSelect(course)}>
      <div className="flex items-start justify-between gap-4">
        <span className="eyebrow">{course.subject}</span>
        <span className={course.is_paid ? "pill pill-paid" : "pill pill-free"}>{course.is_paid ? `$${course.price}` : "Free"}</span>
      </div>
      <h3 className="mt-4 font-display text-2xl leading-tight text-ink">{course.course_title}</h3>
      <div className="mt-6 flex flex-wrap gap-x-4 gap-y-2 text-sm text-slate-600">
        <span>{course.level}</span><span>{course.content_duration} hrs</span><span>{formatNumber(course.num_subscribers)} learners</span>
      </div>
      {course.explanation && <p className="mt-4 border-t border-ink/10 pt-3 text-xs leading-relaxed text-slate-500">{course.explanation}</p>}
    </button>
  );
}

function App() {
  const [courses, setCourses] = useState([]);
  const [recommendations, setRecommendations] = useState([]);
  const [learningPath, setLearningPath] = useState([]);
  const [selectedCourse, setSelectedCourse] = useState(null);
  const [query, setQuery] = useState("");
  const [filters, setFilters] = useState({ subject: "", level: "", is_paid: "" });
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [profile, setProfile] = useState({ subject: "web development", level: "beginner level", hours_per_week: 5, is_paid: "" });

  useEffect(() => {
    async function loadCourses() {
      setLoading(true);
      setError("");
      try {
        const params = Object.fromEntries(Object.entries(filters).filter(([, value]) => value !== ""));
        const response = await api.get("/courses", { params });
        setCourses(response.data.courses);
      } catch {
        setError("Could not reach PathFinder. Start the API on port 8000 and try again.");
      } finally { setLoading(false); }
    }
    loadCourses();
  }, [filters]);

  async function handleSearch(event) {
    event.preventDefault();
    if (!query.trim()) return;
    setLoading(true); setError(""); setRecommendations([]); setSelectedCourse(null);
    try {
      const response = await api.get("/search", { params: { q: query.trim(), limit: 60 } });
      setCourses(response.data.courses);
    } catch { setError("Search is unavailable right now."); }
    finally { setLoading(false); }
  }

  async function selectCourse(course) {
    setSelectedCourse(course); setError("");
    try {
      const response = await api.get("/recommend", { params: { title: course.course_title, top_n: 6 } });
      setRecommendations(response.data.recommendations);
    } catch { setError("Recommendations could not be loaded for this course."); }
  }

  async function buildLearningPath(event) {
    event.preventDefault(); setError("");
    try {
      const params = { ...profile, hours_per_week: Number(profile.hours_per_week) };
      if (params.is_paid === "") delete params.is_paid;
      const response = await api.post("/learning-path", params);
      setLearningPath(response.data.learning_path);
      requestAnimationFrame(() => document.getElementById("personalized-route")?.scrollIntoView({ behavior: "smooth", block: "start" }));
    } catch { setError("A learning path could not be created for that profile."); }
  }

  return (
    <main className="min-h-screen bg-paper text-ink">
      <header className="border-b border-ink/10">
        <div className="mx-auto flex max-w-7xl items-center justify-between px-6 py-5 lg:px-10">
          <div className="flex items-center gap-3"><span className="brand-mark">P</span><span className="font-display text-2xl">PathFinder</span></div>
          <span className="hidden text-xs font-bold uppercase tracking-[0.2em] text-moss sm:block">Learn with direction</span>
        </div>
      </header>

      <section className="hero-band">
        <div className="mx-auto max-w-7xl px-6 py-16 lg:px-10 lg:py-24">
          <p className="eyebrow text-lime">COURSE DISCOVERY, REFINED</p>
          <h1 className="mt-5 max-w-3xl font-display text-5xl leading-[0.98] text-white sm:text-7xl">Your next useful skill is closer than you think.</h1>
          <form onSubmit={handleSearch} className="mt-10 flex max-w-2xl gap-2 rounded-full bg-white p-2 shadow-xl">
            <input aria-label="Search course titles" value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Search course titles..." className="min-w-0 flex-1 rounded-full bg-transparent px-5 py-3 text-base text-ink outline-none" />
            <button className="rounded-full bg-lime px-6 py-3 font-bold text-ink transition hover:bg-white">Search</button>
          </form>
        </div>
      </section>

      <div className="mx-auto grid max-w-7xl gap-10 px-6 py-12 lg:grid-cols-[220px_1fr] lg:px-10">
        <aside className="self-start lg:sticky lg:top-6">
          <div className="flex items-center justify-between"><h2 className="font-display text-2xl">Narrow it down</h2><button className="text-xs font-bold uppercase tracking-wider text-moss" onClick={() => { setFilters({ subject: "", level: "", is_paid: "" }); setQuery(""); }}>Reset</button></div>
          <div className="mt-6 space-y-5">
            <label className="filter-label">Subject<select value={filters.subject} onChange={(e) => setFilters({ ...filters, subject: e.target.value })}><option value="">All subjects</option><option>business finance</option><option>graphic design</option><option>musical instruments</option><option>web development</option></select></label>
            <label className="filter-label">Level<select value={filters.level} onChange={(e) => setFilters({ ...filters, level: e.target.value })}><option value="">All levels</option><option>beginner level</option><option>intermediate level</option><option>expert level</option><option>all levels</option></select></label>
            <label className="filter-label">Access<select value={filters.is_paid} onChange={(e) => setFilters({ ...filters, is_paid: e.target.value })}><option value="">Paid + free</option><option value="true">Paid only</option><option value="false">Free only</option></select></label>
          </div>
          <form onSubmit={buildLearningPath} className="mt-10 border-t border-ink/10 pt-6">
            <p className="eyebrow text-moss">BUILD A PATH</p>
            <div className="mt-4 space-y-4">
              <label className="filter-label">Goal subject<input value={profile.subject} onChange={(e) => setProfile({ ...profile, subject: e.target.value })} className="rounded border border-ink/15 bg-white p-2 text-sm font-normal normal-case tracking-normal" /></label>
              <label className="filter-label">Starting level<select value={profile.level} onChange={(e) => setProfile({ ...profile, level: e.target.value })}><option>beginner level</option><option>intermediate level</option><option>expert level</option></select></label>
              <label className="filter-label">Hours per week<input type="number" min="1" max="100" value={profile.hours_per_week} onChange={(e) => setProfile({ ...profile, hours_per_week: e.target.value })} className="rounded border border-ink/15 bg-white p-2 text-sm font-normal normal-case tracking-normal" /></label>
              <button className="w-full rounded-full bg-moss px-4 py-3 text-sm font-bold text-white transition hover:bg-ink">Generate path</button>
            </div>
          </form>
        </aside>

        <section>
          <div className="mb-6 flex items-end justify-between"><div><p className="eyebrow text-moss">EXPLORE THE CATALOG</p><h2 className="mt-2 font-display text-4xl">Courses for your path</h2></div><span className="text-sm text-slate-500">{courses.length} shown</span></div>
          {error && <p className="mb-6 rounded-xl border border-red-200 bg-red-50 p-4 text-sm text-red-800">{error}</p>}
          {loading ? <p className="py-16 text-slate-500">Loading courses...</p> : courses.length ? <div className="grid gap-4 md:grid-cols-2">{courses.map((course) => <CourseCard key={course.course_title} course={course} onSelect={selectCourse} selected={selectedCourse?.course_title === course.course_title} />)}</div> : <p className="py-16 text-slate-500">No courses match that search.</p>}
        </section>
      </div>

      {learningPath.length > 0 && <section id="personalized-route" className="scroll-mt-6 border-y border-ink/10 bg-white/50"><div className="mx-auto max-w-7xl px-6 py-12 lg:px-10"><p className="eyebrow text-moss">YOUR PERSONALIZED ROUTE</p><h2 className="mt-2 font-display text-4xl">A practical learning path</h2><p className="mt-3 text-sm text-slate-600">Goal matched to the {learningPath[0].subject} catalog.</p><div className="mt-8 grid gap-4 md:grid-cols-3">{learningPath.map((course) => <CourseCard key={course.course_title} course={course} onSelect={selectCourse} />)}</div></div></section>}

      {selectedCourse && <section className="recommendation-band"><div className="mx-auto max-w-7xl px-6 py-14 lg:px-10"><p className="eyebrow text-lime">BECAUSE YOU PICKED</p><h2 className="mt-3 max-w-3xl font-display text-4xl text-white">{selectedCourse.course_title}</h2><div className="mt-10 grid gap-4 md:grid-cols-3">{recommendations.map((course) => <CourseCard key={course.course_title} course={course} onSelect={selectCourse} />)}</div></div></section>}
    </main>
  );
}

export default App;
