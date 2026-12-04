import type { ImageMetadata } from "astro";
import howToSolveItCover from "../assets/books/how-to-solve-it-cover.png";
import howToSolveItReading from "../assets/books/how-to-solve-it-reading.jpg";
import pachinkoCover from "../assets/books/pachinko-cover.jpg";
import pachinkoReading from "../assets/books/pachinko-reading.jpg";

export interface Book {
  title: string;
  author: string;
  note?: string;
  readYear?: number;
  photos?: { src: ImageMetadata; alt: string }[];
}

// Add books here, most recently read first. Notes and reading years are optional.
export const books: Book[] = [
  {
    title: "How to Solve It",
    author: "George Pólya",
    photos: [
      { src: howToSolveItCover, alt: "Geometric cover of the Princeton Science Library edition of How to Solve It" },
      { src: howToSolveItReading, alt: "A page titled “A Rate Problem” with a diagram of water filling a cone" }
    ]
  },
  {
    title: "Pachinko",
    author: "Min Jin Lee",
    photos: [
      { src: pachinkoCover, alt: "A copy of Pachinko by Min Jin Lee resting on a laptop" },
      { src: pachinkoReading, alt: "Reading Pachinko beside a window overlooking the city" }
    ]
  }
];
