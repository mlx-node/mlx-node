import { FaqSection, type FaqItem } from '@/components/arc/blocks/faq-section/faq-section';
import arc from '@/components/arc/blocks/faq-section/faq-section.module.css';
import { faqContact } from '@/data/faq';
import { IslandIds } from '@/ui/IslandIds';
import { ArrowRight, Plus } from 'lucide-react';

import styles from './Faq.module.css';

/**
 * C8. Arc faq-section as one accordion. Answers are plain text, so the ones with numbers name their source in words.
 * The empty description hides the block's sample line under the heading.
 *
 * The accordion mounts an answer only when it opens, so it sits in a script-only box. The <noscript> list holds every
 * question and answer from the same data in the built HTML, as native details elements that open without a script,
 * drawn with the block's own classes.
 */
export default function Faq({ title, items }: { title: string; items: FaqItem[] }) {
  return (
    <IslandIds name="faq">
      <div data-js-only="">
        <FaqSection
          variant="accordion"
          multiple={false}
          title={title}
          description=""
          items={items}
          contact={faqContact}
        />
      </div>
      <noscript>
        <section className={`${arc.faq} ${arc.accordion}`} aria-labelledby="faq-plain-title">
          <div className={arc.stack}>
            <div className={arc.intro}>
              <h2 id="faq-plain-title" className={arc.title}>
                {title}
              </h2>
            </div>
            <ul className={arc.list}>
              {items.map((item, index) => (
                <li key={item.question} className={arc.item}>
                  <details className={styles.details} open={index === 0}>
                    <summary className={`${arc.trigger} ${styles.summary}`}>
                      <h3 className={`${arc.heading} ${arc.question}`}>{item.question}</h3>
                      <Plus className={`${arc.icon} ${styles.icon}`} size={18} strokeWidth={1.75} aria-hidden="true" />
                    </summary>
                    <p className={arc.answer}>{item.answer}</p>
                  </details>
                </li>
              ))}
            </ul>
            <a className={arc.contact} href={faqContact.href}>
              <span className={arc.contactText}>
                <span>{faqContact.label}</span>
                <span>{faqContact.description}</span>
              </span>
              <ArrowRight className={arc.contactArrow} size={16} strokeWidth={1.75} aria-hidden="true" />
            </a>
          </div>
        </section>
      </noscript>
    </IslandIds>
  );
}
