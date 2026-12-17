// Ecrit le decoupage training/test utilise aux sections 2 a 5 (memes fonctions),
// pour que le deep learning (Python) utilise exactement les memes images.
// Usage : LBP.exe [dossier_des_images] [fichier_sortie]   (defaut : C:/CNRPark decoupage.csv)
#include <opencv2/opencv.hpp>

#include <algorithm>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

const int N_PAR_CLASSE = 500;  // 500 training puis 500 test par classe

std::vector<std::string> listerImages(const std::string& racine, const std::string& classe)
{
    std::vector<cv::String> tous;
    cv::glob(racine + "/*.jpg", tous, true);

    std::vector<std::string> images;
    for (const auto& f : tous)
    {
        std::string chemin = f;
        std::replace(chemin.begin(), chemin.end(), '\\', '/');
        if (chemin.find("/" + classe + "/") != std::string::npos)
            images.push_back(chemin);
    }
    std::sort(images.begin(), images.end());
    std::mt19937 generateur(42);
    std::shuffle(images.begin(), images.end(), generateur);
    return images;
}

int main(int argc, char** argv)
{
    const std::string racine = argc > 1 ? argv[1] : "C:/CNRPark";
    const std::string sortie = argc > 2 ? argv[2] : "decoupage.csv";
    std::ofstream csv(sortie);
    csv << "jeu;classe;fichier\n";
    const char* classes[2] = { "free", "busy" };
    for (int c = 0; c < 2; ++c)
    {
        const auto fichiers = listerImages(racine, classes[c]);
        if (fichiers.size() < 2 * N_PAR_CLASSE)
        {
            std::cerr << "Pas assez d'images dans " << racine << '\n';
            return 1;
        }
        for (int i = 0; i < 2 * N_PAR_CLASSE; ++i)
            csv << (i < N_PAR_CLASSE ? "training" : "test") << ';' << c << ';' << fichiers[i] << '\n';
    }
    std::cout << "Ecrit : " << sortie << '\n';
    return 0;
}
