
import { useEffect, useState } from "react";
import "./LandingPage.css";

function WellnessIllustration() {
  return (
    <div className="wellness-illustration" aria-label="Illustration representing student wellbeing">
      <div className="illustration-orbit orbit-one" />
      <div className="illustration-orbit orbit-two" />
      <div className="illustration-sun" />

      <div className="illustration-plant plant-left">
        <span />
        <span />
        <span />
      </div>

      <div className="illustration-person">
        <div className="person-hair" />
        <div className="person-head" />
        <div className="person-body" />
        <div className="person-arm arm-left" />
        <div className="person-arm arm-right" />
      </div>

      <div className="illustration-ground" />

      <div className="floating-note note-one">
        <span>✦</span> Take a breath
      </div>
      <div className="floating-note note-two">
        <span>♡</span> Your wellbeing matters
      </div>
    </div>
  );
}

export default function LandingPage({ onStart, onShowHelp }) {
  const [scrolled, setScrolled] = useState(false);
  const [menuOpen, setMenuOpen] = useState(false);

  useEffect(() => {
    const handleScroll = () => setScrolled(window.scrollY > 24);

    handleScroll();
    window.addEventListener("scroll", handleScroll, { passive: true });

    return () => window.removeEventListener("scroll", handleScroll);
  }, []);

  const closeMenu = () => setMenuOpen(false);

  return (
    <div className="landing-page" id="home">
      <header className={`landing-navbar ${scrolled ? "navbar-scrolled" : ""}`}>
        <a className="landing-brand" href="#home" onClick={closeMenu}>
          <span className="landing-brand-icon">N</span>
          <span>Neuro<span>Tune</span></span>
        </a>

        <button
          className="mobile-menu-toggle"
          aria-label="Toggle navigation"
          aria-expanded={menuOpen}
          onClick={() => setMenuOpen(!menuOpen)}
        >
          <span />
          <span />
          <span />
        </button>

        <nav className={menuOpen ? "landing-nav nav-open" : "landing-nav"}>
          <a href="#home" onClick={closeMenu}>Home</a>
          <a href="#about" onClick={closeMenu}>About</a>
          <a href="#features" onClick={closeMenu}>Features</a>
          <a href="#how-it-works" onClick={closeMenu}>How it works</a>
          <button
            className="nav-help"
            onClick={() => { closeMenu(); onShowHelp(); }}
          >Get Help</button>
          <button
            className="nav-login"
            onClick={() => {
              closeMenu();
              onStart("login");
            }}
          >
            Student Login
          </button>
          <button
            className="nav-cta"
            onClick={() => {
              closeMenu();
              onStart("register");
            }}
          >
            Get Started <span>↗</span>
          </button>
        </nav>
      </header>

      <main>
        <section className="landing-hero">
          <div className="hero-content">
            <div className="hero-label">
              <span className="hero-label-dot" />
              A LITTLE SPACE FOR YOU
            </div>

            <h1>
              Your mind deserves
              <br />
              <span>a moment of</span>
              <br />
              <span className="hero-highlight">peace.</span>
            </h1>

            <p className="hero-description">
              Student life can feel overwhelming. NeuroTune helps you
              pause, understand how you feel, and explore small steps
              towards your emotional wellbeing.
            </p>

            <div className="hero-actions">
              <button
                className="hero-primary-button"
                onClick={() => onStart("register")}
              >
                Begin your journey <span>→</span>
              </button>

              <a className="hero-secondary-button" href="#about">
                Discover NeuroTune <span>↓</span>
              </a>
            </div>

            <div className="hero-caption">
              <span className="caption-heart">♡</span>
              A safe space to pause, reflect and reconnect.
            </div>
          </div>

          <div className="hero-visual">
            <WellnessIllustration />
          </div>
        </section>

        <section className="landing-about" id="about">
          <span className="landing-section-label">ABOUT NEUROTUNE</span>
          <h2>
            Because your wellbeing
            <br />
            <span>matters just as much.</span>
          </h2>
          <p>
            NeuroTune is a student wellbeing prototype designed to help
            students reflect on their emotional experiences and discover
            supportive activities such as music and yoga.
          </p>
        </section>

        <section className="landing-features" id="features">
          <div className="landing-section-heading">
            <span className="landing-section-label">EXPLORE YOUR SPACE</span>
            <h2>Small steps. More mindful moments.</h2>
            <p>Explore tools designed to support your everyday wellbeing.</p>
          </div>

          <div className="landing-feature-grid">
            <article className="landing-feature-card">
              <span className="feature-icon">☼</span>
              <h3>Emotional check-ins</h3>
              <p>Reflect on how you have been feeling through a guided questionnaire.</p>
            </article>

            <article className="landing-feature-card">
              <span className="feature-icon">♫</span>
              <h3>Music therapy</h3>
              <p>Explore calming music as one possible way to create a mindful pause.</p>
            </article>

            <article className="landing-feature-card">
              <span className="feature-icon">❋</span>
              <h3>Yoga and mindfulness</h3>
              <p>Discover gentle activities that encourage relaxation and awareness.</p>
            </article>
          </div>
        </section>

        <section className="landing-how" id="how-it-works">
          <span className="landing-section-label">YOUR JOURNEY</span>
          <h2>A simple place to begin.</h2>

          <div className="landing-steps">
            <div><span>01</span><h3>Create an account</h3><p>Set up your student account.</p></div>
            <div><span>02</span><h3>Check in</h3><p>Reflect through a guided questionnaire.</p></div>
            <div><span>03</span><h3>Explore</h3><p>Review suggestions and discover supportive activities.</p></div>
          </div>
        </section>

        <section className="landing-cta">
          <span className="landing-section-label">START AT YOUR OWN PACE</span>
          <h2>Give yourself a moment.</h2>
          <p>You don't have to figure everything out at once.</p>
          <button onClick={() => onStart("register")}>
            Get started <span>→</span>
          </button>
        </section>
      </main>

      <footer className="landing-footer">
        <a className="landing-brand" href="#home">
          <span className="landing-brand-icon">N</span>
          <span>Neuro<span>Tune</span></span>
        </a>
        <p>Student wellbeing prototype · Not a diagnostic service</p>
      </footer>
    </div>
  );
}
