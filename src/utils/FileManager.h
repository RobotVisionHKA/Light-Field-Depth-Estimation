// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) Hochschule Karlsruhe - University of Applied Sciences,
//               Niclas Zeller, Aymeric Fleith, Julian Zirbel
#pragma once

#include <iostream>
#include <string>
#include <vector>
#include <chrono>
#include <iomanip>
#include <sstream>
#include <ctime>
#include <filesystem>
#include <algorithm>

namespace fs = std::filesystem;

namespace fileManagement
{
    enum CopyOption
    {
        OverwriteExistingFile,
        KeepExistingFile
    };

    enum MkDirOption
    {
          createRecursively,
    };

    bool dirExists(const std::string&  sPath);
    bool parentDirExists(const std::string&  sPath);
    bool fileExists(const std::string&  sPath);

    bool listDirectoryContents(const std::string&  sPath, std::vector<std::string> &vFileList);
    bool listDirectoryContents(const std::string&  sPath, const std::string&  sExtention, std::vector<std::string> &vFileList);

    bool cpFile(const std::string&  sPath_source, const std::string& sPath_destination);
    bool cpFile(const std::string&  sPath_source, const std::string& sPath_destination, const CopyOption&);

    bool createDir(const std::string&  sPath);
    bool createDir(const std::string&  sPath, MkDirOption Option);
    bool createCurrentDateDir(const std::string&  sPath);

    bool checkExtension(const std::string&  sPath, const std::string&  sExtRef);
    bool checkAccess(const std::string&  sPath);



    // Old options
    bool Exists(std::string sPath);

    void DisplayFiles(std::string sPath, std::string sExtension);
    bool SelectFile(std::string sPath, std::string sExtension, std::string &sOutputPath );
    bool GetFileList(std::string sPath, std::string sExtension, std::vector<std::string> &vFileList);
    bool CreateDir(std::string sPath);

    std::string getFilePathWithoutExt(std::string sPath);
    std::string getExtension(const std::string& sPath);

    bool FileCopy(std::string sSource, std::string sDestination, fileManagement::CopyOption option);

};

