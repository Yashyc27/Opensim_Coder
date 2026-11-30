import { useEffect, type DependencyList, type RefObject } from "react";
import { useGSAP } from "@gsap/react";
import gsap from "gsap";
import { ScrollTrigger } from "gsap/ScrollTrigger";

gsap.registerPlugin(useGSAP, ScrollTrigger);
ScrollTrigger.config({ ignoreMobileResize: true });

export function usePageMotion(
  containerRef: RefObject<HTMLElement | null>,
  deps: DependencyList = []
) {
  useGSAP(
    () => {
      const root = containerRef.current;
      if (!root) return;

      const mm = gsap.matchMedia();

      mm.add("(prefers-reduced-motion: no-preference)", () => {
        const heroItems = root.querySelectorAll<HTMLElement>('[data-gsap="hero"]');
        if (heroItems.length > 0) {
          gsap.from(heroItems, {
            opacity: 0,
            y: 26,
            scale: 0.985,
            duration: 0.56,
            stagger: 0.075,
            ease: "power3.out",
            clearProps: "transform,opacity",
          });
        }

        const parallaxItems = root.querySelectorAll<HTMLElement>('[data-gsap="parallax"]');
        parallaxItems.forEach((layer) => {
          gsap.to(layer, {
            yPercent: -14,
            scale: 1.04,
            ease: "none",
            scrollTrigger: {
              trigger: root,
              start: "top top",
              end: "bottom top",
              scrub: 0.8,
              markers: false,
            },
          });
        });

        const progressBar = document.querySelector<HTMLElement>('[data-gsap="scroll-progress"]');
        if (progressBar) {
          gsap.fromTo(
            progressBar,
            { scaleX: 0 },
            {
              scaleX: 1,
              ease: "none",
              scrollTrigger: {
                trigger: root,
                start: "top top",
                end: "bottom bottom",
                scrub: true,
                markers: false,
              },
            }
          );
        }

        const revealItems = gsap.utils.toArray<HTMLElement>('[data-gsap="reveal"]', root);
        if (revealItems.length > 0) {
          gsap.set(revealItems, { opacity: 0, y: 30 });
          ScrollTrigger.batch(revealItems, {
            start: "top 93%",
            once: true,
            onEnter: (batch) => {
              gsap.to(batch, {
                opacity: 1,
                y: 0,
                duration: 0.54,
                stagger: 0.08,
                ease: "power2.out",
                overwrite: true,
                clearProps: "transform,opacity",
              });
            },
          });
        }

        const barFills = gsap.utils.toArray<HTMLElement>('[data-gsap="bar-fill"]', root);
        if (barFills.length > 0) {
          gsap.set(barFills, { scaleX: 0, transformOrigin: "left center" });
          ScrollTrigger.batch(barFills, {
            start: "top 95%",
            once: true,
            onEnter: (batch) => {
              gsap.to(batch, {
                scaleX: 1,
                duration: 0.6,
                stagger: 0.045,
                ease: "power2.out",
                overwrite: true,
                clearProps: "transform",
              });
            },
          });
        }
      });

      mm.add("(min-width: 981px) and (prefers-reduced-motion: no-preference)", () => {
        const shell = root.querySelector<HTMLElement>('[data-gsap="h-scroll-shell"]');
        const viewport = root.querySelector<HTMLElement>('[data-gsap="h-scroll-wrap"]');
        const track = root.querySelector<HTMLElement>('[data-gsap="h-scroll-track"]');
        const trackFill = root.querySelector<HTMLElement>('[data-gsap="h-scroll-fill"]');

        if (!shell || !viewport || !track) return;

        const scrollDistance = () => Math.max(0, track.scrollWidth - viewport.clientWidth);
        if (scrollDistance() <= 8) return;

        const horizontalTween = gsap.to(track, {
          x: () => -scrollDistance(),
          ease: "none",
          scrollTrigger: {
            trigger: shell,
            start: "top 86px",
            end: () => `+=${Math.max(scrollDistance(), 320)}`,
            pin: true,
            scrub: 0.8,
            anticipatePin: 1,
            invalidateOnRefresh: true,
            markers: false,
            onUpdate: (self) => {
              if (trackFill) {
                gsap.set(trackFill, { scaleX: 0.2 + 0.8 * self.progress });
              }
            },
          },
        });

        const slides = gsap.utils.toArray<HTMLElement>('[data-gsap="h-slide"]', track);
        slides.slice(2).forEach((slide) => {
          gsap.fromTo(
            slide,
            { scale: 0.96, opacity: 0.86 },
            {
              scale: 1,
              opacity: 1,
              ease: "none",
              scrollTrigger: {
                trigger: slide,
                containerAnimation: horizontalTween,
                start: "left 92%",
                end: "left 58%",
                scrub: true,
                markers: false,
              },
            }
          );
        });
      });

      mm.add("(prefers-reduced-motion: reduce)", () => {
        const allTargets = root.querySelectorAll<HTMLElement>("[data-gsap]");
        if (allTargets.length > 0) {
          gsap.set(allTargets, { opacity: 1, y: 0, x: 0, scale: 1, scaleX: 1, clearProps: "all" });
        }
      });

      ScrollTrigger.sort();
      ScrollTrigger.refresh();

      let cancelled = false;
      document.fonts?.ready.then(() => {
        if (!cancelled) {
          ScrollTrigger.refresh();
        }
      });

      return () => {
        cancelled = true;
      };
    },
    { scope: containerRef, dependencies: [...deps], revertOnUpdate: true }
  );
}

export function useScrollTriggerRefresh(deps: DependencyList) {
  useEffect(() => {
    const id = window.requestAnimationFrame(() => {
      ScrollTrigger.refresh();
    });
    return () => window.cancelAnimationFrame(id);
  }, deps);
}
